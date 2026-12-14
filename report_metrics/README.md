# Pinch recognition in first-person grayscale video

## Checking the reported results

Extract the folder and run `python check_results.py` with Python 3.9 or later. The script uses only the standard library. It recalculates Tables III and IV from saved decisions, shows the group and gap analyses, and reads the recorded timings for Table V. It does not run neural inference or benchmark a new machine.

## Data

Each row in predictions.csv describes one of 3,934 aligned grayscale test hands. The crop ID is the zero-based row in the original test array. Group is the capture group. A label of 1 means thumb–index contact. The cached and student gaps are measured in palm units. The image score is the pinch probability. The last two columns are the binary outputs of the same geometric classifier on predicted and cached MediaPipe coordinates, respectively. The fusion decision requires a student gap below 0.60 and an image score at least 0.5686260461807251.

The image rows in Fig. 1 are 531, 2153 and 268. Fig. 7 uses 3579 and 851. The report shows rounded scores. The script uses the stored values.

The file video.json contains the original CPU replay summary. The two modes process the same 3,918 frames. Timing covers processing and rendering, excluding decoding, display and pointer events. Agreement checks active-hand presence and pinch state. The recording has no frame-level contact labels.

This supplement contains no original images, video, inference code or trained weights. Keep the project source, model files and inference instructions in the main repository.
