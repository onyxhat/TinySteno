# Stale Meeting Title & Stale Audio Devices Fix Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix two TUI session defects: the previous meeting's name stays in Home's Name field after a completed session, and recording breaks after audio devices change between sessions until the app is restarted.

**Architecture:** Defect 1 is fixed in the TUI layer: the app records that a session consumed the typed name (`finish_recording`), and Home clears the `#name` Input on resume when that happened. Defect 2 is fixed in `AudioRecorder`: PortAudio's device table is a snapshot taken at `Pa_Initialize` (first `import sounddevice`) and is never updated, so every `start()` first re-initializes PortAudio (`sd._terminate()` + `sd._initialize()`), making the current devices and the current system default visible. This covers both the TUI and the `record` CLI, since both go through `AudioRecorder.start()`.

**Tech Stack:** Python, Textual (TUI, tested with `App.run_test()` pilots), sounddevice 0.5.x / PortAudio, pytest via `uv run pytest`.

**Spec:** The user's defect report (no separate doc):
1. *"When starting a new meeting after completing another — the Name/Title of the previous meeting remains and needs to be cleared out or replaced for the next session."*
2. *"Recording appears to break if there are audio device changes between sessions and the application needs to be restarted to regain functionality. Suggestion: audio devices should be refreshed when the `record` session starts each time."*

**Validated root causes:**
1. `HomeScreen` lives at the bottom of the screen stack for the app's lifetime; nothing ever writes the `#name` `Input.value` after `compose()`, and `on_screen_resume()` (home.py:108) refreshes recordings/personas/hint but not the name.
2. `AudioRecorder._get_default_input_device()` (recorder.py:171) queries PortAudio's device snapshot from process start. PortAudio never re-enumerates; a device unplugged/plugged or a changed system default after that is invisible, so the next `start()` opens a stale/gone device index and fails (or records from the wrong device). Restart works because PortAudio re-initializes. `sd._terminate()`/`sd._initialize()` exist in the installed sounddevice 0.5.5 and a refresh cycle was verified to work on this machine.

## Global Constraints

- Everything Python runs through `uv` (`uv run pytest`, `uv run pylint $(git ls-files '*.py')`); pylint must pass, max line length 100.
- `broad-exception-caught` is accepted style for hardware calls (.pylintrc) — the device refresh may catch broadly.
- TUI screens take all side effects through `TuiDeps` and must not import `tinysteno.main`.
- One behavior decision pinned here: the name clears only after a recording was successfully stopped and saved (the `finish_recording` hand-off). A failed start, a discard, and a failed save keep the name so the user can retry the same meeting. Visiting Settings/menu never clears it.
- The PortAudio refresh must only run when no PortAudio stream is open in this process. `AudioRecorder.start()` is only reachable from `IDLE` (streams closed by `stop()`/`discard()`), and the TUI serializes sessions via `_session_busy()`; state this in the helper's docstring rather than adding locking.

## Review Focus

Failure modes the report implies that need pinning tests (each added to its owning task below):

1. A name typed, then Settings opened and closed without recording → name must remain (Task 1 test).
2. Recorder fails to start (no mic) → back on Home, name must remain for retry (Task 1 test).
3. `sd._terminate()`/`sd._initialize()` raising must not prevent recording from starting (Task 2 test).
4. The refresh must happen *before* device discovery, or it does nothing (Task 2 ordering test).
5. `sounddevice` missing entirely (`sd is None`) → refresh must no-op, leaving the existing "No audio input devices found" path intact (Task 2 test).

---

### Task 1: Clear the meeting name after a completed session

**Files:**
- Modify: `tinysteno/tui/app.py` (around `finish_recording`, :193)
- Modify: `tinysteno/tui/home.py` (`on_screen_resume`, :108)
- Test: `tests/test_tui_home.py`

**Interfaces:**
- Consumes: existing flow — `HomeScreen._start()` → `TinyStenoApp.start_recording` → `RecordingScreen` → `TinyStenoApp.finish_recording` → Processing/Result → pop back to Home → `HomeScreen.on_screen_resume()`.
- Produces: `TinyStenoApp.name_used: bool` attribute, `False` in `__init__`, set `True` in `finish_recording()`; `HomeScreen.on_screen_resume()` reads it, and when `True` sets the `#name` Input's value to `""` and resets the flag to `False`.

- [ ] **Step 1: Write the failing tests** in `tests/test_tui_home.py` (async pilot tests, following the `FakeRecorder`/`make_deps` pattern in `tests/tui_fakes.py` and the `_record_to_result`/`_settle` helpers in `tests/test_tui_result.py` — re-create small local helpers rather than importing another test module's privates):

```python
async def test_name_clears_after_a_completed_session(tmp_path):
    # Type "Sync" into #name, run record→stop→result, press "n" to return Home.
    # Assert: app.screen is the HomeScreen and query_one("#name", Input).value == ""

async def test_name_stays_when_recorder_fails_to_start(tmp_path):
    # FakeRecorder(tmp_path, start_error=RuntimeError("no mic")); type "Sync", press record.
    # After workers settle, back on Home: assert #name value is still "Sync".

async def test_name_stays_after_visiting_settings(tmp_path):
    # Type "Sync", open the menu destination "settings" via app.open_destination,
    # pop back (escape). Assert #name value is still "Sync".
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_tui_home.py -v -k name`
Expected: `test_name_clears_after_a_completed_session` FAILS (value still "Sync"); the other two PASS already (they pin current behavior against regressions — keep them).

- [ ] **Step 3: Implement.** In `TinyStenoApp.__init__`: `self.name_used = False` with a one-line comment that Home clears the Name field on resume when a session consumed it. In `finish_recording()`: `self.name_used = True`. In `HomeScreen.on_screen_resume()`: if `self.app.name_used`, set `self.query_one("#name", Input).value = ""` and `self.app.name_used = False`.

- [ ] **Step 4: Run the TUI tests**

Run: `uv run pytest tests/test_tui_home.py tests/test_tui_result.py tests/test_tui_recording.py tests/test_tui_session.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add tinysteno/tui/app.py tinysteno/tui/home.py tests/test_tui_home.py
git commit -m "fix(tui): clear the meeting name after a completed session"
```

### Task 2: Refresh PortAudio's device list when a recording starts

**Files:**
- Modify: `tinysteno/recorder.py` (new module-level helper + one call in `_open_streams`, :276)
- Test: `tests/test_recorder.py`

**Interfaces:**
- Consumes: module-global `sd` (may be `None` when the import failed), `AudioRecorder._open_streams()`.
- Produces: `_refresh_devices() -> None`, module-level in `tinysteno/recorder.py`, called as the first statement of `_open_streams()` (before `_get_default_input_device()`).

- [ ] **Step 1: Write the failing tests** in `tests/test_recorder.py`, using the existing `patch("tinysteno.recorder.sd")` + `_stub_input_device` pattern:

```python
def test_start_refreshes_portaudio_before_querying_devices(tmp_path):
    # With mock_sd, rec.start(); names = [name for name, *_ in mock_sd.mock_calls]
    # assert names.index("_terminate") < names.index("query_devices")
    # assert names.index("_initialize") < names.index("query_devices")
    # assert names.index("_terminate") < names.index("_initialize")
    # rec.discard()

def test_start_survives_a_failing_device_refresh(tmp_path):
    # mock_sd._terminate.side_effect = Exception("PortAudio busy")
    # rec.start() must still return a wav path; rec.discard()

def test_refresh_devices_without_sounddevice_is_a_no_op():
    # with patch("tinysteno.recorder.sd", None): _refresh_devices()  (must not raise)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `uv run pytest tests/test_recorder.py -v -k refresh`
Expected: FAIL (`_terminate` not in mock_calls; `_refresh_devices` not defined)

- [ ] **Step 3: Implement `_refresh_devices() -> None`** in `tinysteno/recorder.py`, near the `sd` import. Docstring must state: PortAudio's device table is a snapshot from `Pa_Initialize` and is never updated, so devices added/removed and a changed system default after process start are invisible until re-initialization; must only be called while no PortAudio stream is open in this process (`start()` is only reachable from `IDLE`). Body: return early when `sd is None`; otherwise `sd._terminate()` then `sd._initialize()` inside one broad `try/except Exception: pass` (best effort — a failed refresh must not block recording; `start()` reports any real device failure afterwards). Suppress pylint `protected-access` on those two lines. Call `_refresh_devices()` as the first statement of `_open_streams()`.

- [ ] **Step 4: Run the recorder tests**

Run: `uv run pytest tests/test_recorder.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add tinysteno/recorder.py tests/test_recorder.py
git commit -m "fix(record): re-initialize PortAudio at session start so device changes are seen"
```

### Task 3: Full verification

- [ ] **Step 1: Run the whole suite and lint**

Run: `uv run pytest` then `uv run pylint $(git ls-files '*.py')`
Expected: all tests PASS; pylint clean.

- [ ] **Step 2: Manual check (needs a human with audio hardware)**

In a terminal: `uv run tinysteno` → record a short named meeting to completion → back on Home the Name field is empty. Then change the input device (e.g. connect/disconnect a headset or switch the system default mic) and start another recording without restarting: it must start and capture from the current default device.

- [ ] **Step 3: Commit anything outstanding** (none expected).
