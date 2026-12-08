# Face Recognition Attendance System

Marks attendance from a webcam using face recognition.

## How it works
1. **Detect** faces with YuNet.
2. **Align** each face and convert it to an embedding with SFace.
3. **Match** it to enrolled people by cosine similarity.
4. **Log** a match seen in 5 consecutive frames to `attendance.csv`, once per day.

YuNet and SFace are pretrained models from the [OpenCV Zoo](https://github.com/opencv/opencv_zoo),
downloaded on first run. This project does not train its own network.

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python capture.py "Your Name"   # SPACE saves a photo; take 15-20
python enroll.py                # build embeddings
python recognize.py             # start attendance
python evaluate.py              # accuracy on test_images/<name>/
```

## Limitations
- No liveness check, so a printed photo can fool it.
- Accuracy drops in poor light, at side angles and with masks.

## Privacy
Face photos and embeddings are listed in `.gitignore`. Enrol people only with their consent.
