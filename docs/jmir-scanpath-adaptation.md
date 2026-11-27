# JMIR/Cilia scanpath CNN adaptation

This candidate follows Cilia et al.'s JMIR workflow: screen gaze coordinates
and timestamps become one scanpath image per usable recording. Consecutive gaze
points are connected chronologically, their intensity encodes relative movement
velocity, and the vertical axis is mirrored. The renderer uses no stimulus
pixels and requires only coordinates, timestamps, dimensions, and validity;
therefore a calibrated webcam session can create the same input type.

The model contains four Conv2D/ReLU/MaxPool blocks followed by two fully
connected layers with dropout. Its 256×256 scanpath representation is the
published image size before the CNN stage.

Evaluation is stricter than the paper's image-level result:

1. split participants into outer folds;
2. render/train only from outer-training participants;
3. augment only those training scanpaths with small translations and intensity
   variations;
4. score untouched recordings of held-out participants;
5. average those recording scores to one participant score.

Consequently, this result must not be compared to the paper's approximately
90% image-level figure. The paper's own participant-separated result was about
71%; this implementation reports participant-level AUC and balanced accuracy.
