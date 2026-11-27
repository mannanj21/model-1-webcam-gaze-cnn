# Frontiers CNN-LSTM: webcam-compatible adaptation

The published model consumes tracker-derived, per-row features.  This project
keeps its CNN1D (64 filters, kernel 3, same padding), max-pool size 1, LSTM
(64 units), dropout 0.4, dense 32/ReLU, dropout 0.4, and sigmoid output.  It
uses Adam, binary cross-entropy, batch size 32, at most 20 epochs, and early
stopping with patience 5.

The following published inputs are deliberately **not** used: CARS score,
left/right point-of-regard columns, left/right gaze-vector columns, and
tracker-produced category fields. They are either target-adjacent clinical
information or unavailable from an ordinary webcam.

The common Cilia/webcam feature contract is:

| Feature | Cilia source | Webcam source |
|---|---|---|
| `gaze_x`, `gaze_y` | normalized screen gaze | calibrated screen gaze |
| `delta_x`, `delta_y`, `speed` | consecutive valid samples | consecutive valid samples |
| `time_fraction` | timestamp within recording | timestamp within recording |
| `tracking_ratio` | valid rows / attempted rows | valid frames / attempted frames |
| `trial_code`, `stimulus_code`, `category_code` | stable Trial002–Trial019 code | same fixed presentation position/code |

The input is reshaped to `(samples, 1, k)`, as in the paper.  Categorical
codes are fixed protocol codes rather than label-derived encodings.  The model
is an experimental screening score only. The primary metric is participant-
disjoint cross-validation; row-level validation is included only as a
reproduction-style benchmark and must never be described as new-child
performance.
