# Webcam substitute stimulus specification v1

The original Cilia session-6 visual assets were not supplied, so Model 1 uses 18 locally generated neutral visual-search displays. This is a task substitute, not a recreation of the original study.

## Per recording

- Logical IDs: `Trial002` through `Trial019`.
- Presentation time: 5 seconds per display.
- Display: nine deterministic geometric objects at distributed screen positions.
- Target: one yellow circle among neutral blue squares/triangles.
- Participant instruction: “Find the yellow circle and observe the display naturally.”
- No click, answer, personal information, or raw video is collected.

The location, distractor arrangement, and target position are generated deterministically from the trial index. Each completed session stores `webcam_session_6_substitute_v1` in its manifest. The 18 recordings retain the session-6-style IDs solely to meet the existing multi-recording CNN input contract.

## Calibration gate

Held-out normalized calibration RMSE at or below `0.18` is required. Higher values are rejected and cannot be scored. A session also needs at least 15 usable recordings and a 60% valid-sample fraction before Model 1 returns any CNN score.
