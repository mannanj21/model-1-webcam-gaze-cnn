# Model 1 methodology

## Representation

The active approach adapts Cilia et al.'s scanpath-image idea. Valid gaze rows are ordered by timestamp, normalized by screen dimensions, vertically mirrored, and joined into lines. Relative movement velocity determines grayscale line intensity; speeds are clipped at the 95th percentile. One 256×256 image represents one participant/stimulus recording.

## Protocol selection

The raw archive has 25 sessions with different task availability and partially overlapping participant groups. Combining all 3,227 recordings would make protocol membership a label shortcut. Sessions 6 and 18 are retained because they are matching social-attention task variants. Participant IDs remain grouping keys, including the two participants occurring in both sessions.

## Model and validation

The CNN uses four Conv2D/ReLU/MaxPool blocks with 16, 32, 64, and 128 channels, adaptive 4×4 pooling, Dense(128)/ReLU, Dropout(0.4), and sigmoid output. Adam and binary cross-entropy train the model; inverse recording-count weighting prevents longer child recordings dominating. In four outer participant folds, augmentation is generated only from training images. Held-out recording scores are averaged to participant scores before metrics are calculated.

## Webcam pipeline

MediaPipe face/iris landmarks run locally in the browser. Nine calibration targets fit screen gaze; only derived numeric features travel to the local server. The same scanpath renderer generates the model input. Calibration and coverage gates can return no score. Raw camera frames are neither uploaded nor stored; all tracks are stopped after each outcome.
