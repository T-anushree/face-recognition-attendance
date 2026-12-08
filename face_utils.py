"""Shared code: model download, face detection (YuNet) and embeddings (SFace)."""
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
EMBEDDINGS = ROOT / "embeddings.npz"
ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR = "face_detection_yunet/face_detection_yunet_2023mar.onnx"
RECOGNIZER = "face_recognition_sface/face_recognition_sface_2021dec.onnx"
THRESHOLD = 0.363  # cosine threshold suggested in OpenCV's SFace example


def model_path(name):
    MODELS.mkdir(exist_ok=True)
    path = MODELS / Path(name).name
    if not path.exists():
        print("Downloading", path.name)
        part = path.with_suffix(".part")
        urlretrieve(ZOO + name, part)
        part.rename(path)
    return str(path)


class FaceEngine:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(model_path(DETECTOR), "", (320, 320), 0.8)
        self.recognizer = cv2.FaceRecognizerSF.create(model_path(RECOGNIZER), "")

    def detect(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return [] if faces is None else faces

    def embed(self, image, face):
        aligned = self.recognizer.alignCrop(image, face)
        vector = self.recognizer.feature(aligned).flatten()
        return vector / np.linalg.norm(vector)


def load_embeddings():
    if not EMBEDDINGS.exists():
        raise SystemExit("No embeddings found. Run: python enroll.py")
    data = np.load(EMBEDDINGS)
    return data["names"], data["vectors"]


def identify(vector, names, vectors, threshold=THRESHOLD):
    scores = vectors @ vector  # cosine similarity (vectors are normalised)
    best = int(np.argmax(scores))
    name = str(names[best]) if scores[best] >= threshold else "Unknown"
    return name, float(scores[best])
