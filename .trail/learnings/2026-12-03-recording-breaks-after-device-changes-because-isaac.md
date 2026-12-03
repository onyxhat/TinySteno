---
title: "Recording breaks after device changes because PortAudio's device list is a snapshot; the Home name field is never cleared"
author: Isaac
date: 2026-12-03
branch: main
cost: { minutes: 5, tokens: 160706 }
id: l-278bcf7f
scope: repo
status: active
src: agent
touches:
  - docs/superpowers/plans/2026-12-03-stale-title-and-device-refresh.md
  - tinysteno/tui/home.py
  - tinysteno/tui/app.py
  - tinysteno/recorder.py
  - tinysteno/main.py
  - tinysteno/tui/recording.py
  - tests/test_recorder.py
---

## Decided
Two defect diagnoses, validated by code reading (fixes planned, not yet implemented — see docs/superpowers/plans/2026-12-03-stale-title-and-device-refresh.md):

1. The previous meeting's name stays in Home's Name field because the HomeScreen lives at the bottom of the Textual screen stack for the app's lifetime and nothing ever writes the Input's value after compose(); on_screen_resume refreshes recordings, personas and the hint but not the name. Planned fix: the app marks the name as consumed in finish_recording (only a successfully saved recording), and Home clears the field on resume. A failed start, a discard and a failed save keep the name for retry.

2. Recording breaks after audio device changes between sessions because PortAudio builds its device table once at Pa_Initialize (triggered by `import sounddevice` at process start) and never re-enumerates: a device plugged/unplugged or a changed system default afterwards is invisible, so the next start() opens a stale/gone device index. Restarting the app works because PortAudio re-initializes. The remedy is `sd._terminate()` + `sd._initialize()` before device discovery at each start() — both exist in sounddevice 0.5.5 and the cycle was verified to work on macOS.

## Tried and ruled out
- Python-side state as the cause of defect 2: a fresh AudioRecorder is built per session (make_recorder in cmd_tui), so no recorder state survives between sessions. The staleness is inside PortAudio.

## Watch out
- `sd._terminate()` must never run while any PortAudio stream is open in the process. It is safe at AudioRecorder.start() because start() is only reachable from IDLE and the TUI serializes sessions via _session_busy(); keep that invariant if sessions ever overlap.
- The macOS system-audio loopback is ScreenCaptureKit, not PortAudio, so the refresh does not touch it.

In the code:
- tinysteno/tui/home.py:108 (on_screen_resume), tinysteno/tui/app.py:193 (finish_recording)
- tinysteno/recorder.py:171 (_get_default_input_device), :276 (_open_streams)
- Verify refresh cycle: uv run python -c "import sounddevice as sd; sd._terminate(); sd._initialize(); print(sd.query_devices(device=None, kind='input'))"
