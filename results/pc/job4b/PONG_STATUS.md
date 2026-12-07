# Pong: tracker gate PASSED (one-shot, first attempt); scoring started
- Tuned on calibration games 1-16 only (tracker/Pong-tuning-notes.md; RAM bytes 49/54 used only as a tuning diagnostic). Frozen palette tracker/Pong-palette.json before labelling.
- Labels (tracker/Pong-calibration-labels.json): my visual estimates (+-1 px) from gridded raw frames of games 17-32 with no detector output shown; 64 ball-visible, 78 left-paddle-visible, 80 right-paddle-visible labels of 80.
- Validation (Pong/tracker_validation.json): ball P=1.0 R=1.0 median 0.5 px p90 0.71; left_paddle P=1.0 R=1.0 median 0.5 p90 1.0; right_paddle P=1.0 R=1.0 median 0.5 p90 0.77 => all pass the prereg thresholds.
- Collect: 32 cal + 128 test, sticky stage run (exit 0). Scoring (chunk 4) started; ~44 s per calibration anchor.
