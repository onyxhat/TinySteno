---
title: "Recording breaks after device changes because PortAudio's device list is a snapshot; the Home name field is never cleared"
author: Isaac
date: 2026-12-03
branch: fix/stale-title-and-device-refresh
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
1. The previous meeting's name stayed in Home's Name field because HomeScreen lives at the bottom of the screen stack for the app's lifetime and nothing reset the Input. Fix: `finish_recording` (only a saved recording) marks the name used; Home clears it on resume via `app.take_name_used()`. A failed start, a discard and a failed save keep the name for retry.

2. Recording broke after audio device changes because PortAudio builds its device table once, at Pa_Initialize (`import sounddevice`), and never re-enumerates; restarting the app was the only refresh. Fix: `_refresh_devices()` runs first in every `AudioRecorder.start()`: it terminates every initialization (Pa_Initialize is reference-counted; sounddevice keeps the count in `sd._initialized`, and its exit handler uses the same loop), then initializes once. A failed terminate is ignored; a failed initialize fails the start with a RuntimeError and the next start retries.

## Tried and ruled out
- Python-side state as the cause: a fresh AudioRecorder is built per session, so nothing survives between sessions. The staleness is inside PortAudio.
- A single `_terminate()` + `_initialize()`: does not re-enumerate if PortAudio was initialized more than once.

## Watch out
- Never refresh while a PortAudio stream is open in the process: Pa_Terminate kills it. Safe today because start() is reachable only from IDLE and the TUI serializes sessions via `_session_busy()`.
- `sd._initialize()` points stderr (fd 2) at /dev/null for its duration, and Textual writes every frame there: the Recording screen calls `app.refresh(layout=True)` once the recorder has started to redraw a frame lost that way.
- The macOS system-audio loopback is ScreenCaptureKit, not PortAudio; the refresh does not touch it.

In the code: tinysteno/recorder.py (`_refresh_devices`, `_open_streams`), tinysteno/tui/recording.py (`_on_started`), tinysteno/tui/app.py (`finish_recording`, `take_name_used`), tinysteno/tui/home.py (`on_screen_resume`).
