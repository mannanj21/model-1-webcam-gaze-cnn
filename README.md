# Model 1 — Webcam Screen-Gaze Scanpath CNN

Model 1 is a local experimental research application. It calibrates laptop-webcam gaze to screen coordinates, turns X/Y/time samples into velocity-encoded scanpath images, and returns one participant-level score. It is not a clinical diagnostic, screening decision, autism probability, or severity score.

## Active architecture

The active model is the JMIR-inspired scanpath CNN:

```text
webcam face/iris landmarks -> 9-point calibration -> gaze X/Y + timestamp
-> 256x256 vertically mirrored, velocity-intensity scanpath image
-> Conv2D(16) -> Conv2D(32) -> Conv2D(64) -> Conv2D(128)
-> MaxPool after each convolution -> Dense(128)/ReLU -> Dropout(0.4)
-> sigmoid recording score -> mean recording score = participant score
```

`ASD` is the positive class (`1`) and `TD` is the negative class (`0`). A higher score means greater learned similarity to the ASD-labelled training group; it is not a diagnosis. The implementation is [jmir.py](src/gaze_heatmap/jmir.py).

## Training data and result

The supplied Cilia Tobii export includes multiple protocols, so the active model uses only the closely matched Session 6 and Session 18 social-attention cohorts. This gives 46 unique children (22 ASD, 24 TD), 842 usable scanpath recordings, 35 mirrored/variant stimuli, and 102,257 valid samples.

Evaluation uses four participant-disjoint folds: every recording of a held-out child remains held out. Five mild translation/intensity variants are generated only from training scanpaths after each split; held-out images are never augmented.

| Metric | Result |
| --- | ---: |
| Participant ROC-AUC | 0.830 |
| Balanced accuracy | 0.761 |
| Sensitivity | 0.773 |
| Specificity | 0.750 |

See [methodology.md](docs/methodology.md) for data selection, preprocessing, training, and webcam operation. See [references.md](docs/references.md) for papers considered.

For every architecture tried, their metrics, their comparability limits, and labelled SVG plots, see [architecture-comparison.md](docs/architecture-comparison.md).

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[api,cnn,dev]"
```

## Use the webcam application

Create an all-data prospective checkpoint only after reviewing its held-out evaluation:

```powershell
screen-gaze-cnn train-jmir-scanpath-all `
  --input data\prepared\cilia_sessions6_18_social.csv `
  --output runs\manual-jmir-scanpath-all `
  --config configs\jmir_scanpath.yaml `
  --device cpu
```

Run it locally:

```powershell
screen-gaze-cnn serve-webcam `
  --checkpoint runs\manual-jmir-scanpath-all\jmir_scanpath_cnn.pt `
  --output runs\webcam-jmir
```

Open `http://127.0.0.1:8001` and click **Start local session**. The stimulus enters browser fullscreen; complete the nine calibration dots and the 18 social-attention proxy scenes. At completion—or on an error—the browser exits fullscreen and stops the camera. Clicking **Start local session** again resets the previous state and starts a fresh capture.

The original Cilia stimulus assets were not included in the supplied download. The displayed face/animal/shared-object scenes are clearly labelled social-attention proxies, not reproductions of original stimulus pixels.

Outputs are local under `runs/webcam-jmir/<session-id>/`:

- `webcam_gaze_samples.csv`: derived gaze samples; no video frames
- `calibration.json`: quality evidence
- `capture_summary.json`: coverage evidence
- `gaze_maps.json`: auxiliary heatmaps
- `prediction.json`: experimental score and disclaimer

## Reproduce data preparation and evaluation

```powershell
screen-gaze-cnn prepare-cilia `
  --source "..\Eye-Tracking Dataset" `
  --output data\prepared\cilia_all_sessions.csv

screen-gaze-cnn select-recording-prefixes `
  --input data\prepared\cilia_all_sessions.csv `
  --output data\prepared\cilia_sessions6_18_social.csv `
  --prefix "6:" `
  --prefix "18:"

screen-gaze-cnn evaluate-jmir-scanpath-cv `
  --input data\prepared\cilia_sessions6_18_social.csv `
  --output runs\manual-jmir-scanpath-cv `
  --config configs\jmir_scanpath.yaml `
  --folds 4 `
  --device cpu
```

## Other candidates and limitations

The earlier heatmap CNN and CARS-free Frontiers-style CNN-LSTM remain comparison candidates, not the active webcam model. Their results are not directly comparable because they used a different 24-child Session 6 cohort. Webcam gaze differs from a dedicated infrared eye tracker, the training cohort is small/site-specific, and the proxy stimuli create domain mismatch. A labelled webcam-collected cohort is required before claiming real-world webcam performance.
