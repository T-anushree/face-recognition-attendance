"""Turn dataset/<name>/*.jpg into face embeddings (with flip augmentation)."""
import cv2
import numpy as np

from face_utils import EMBEDDINGS, ROOT, FaceEngine


def main():
    engine, names, vectors = FaceEngine(), [], []
    for path in sorted((ROOT / "dataset").glob("*/*")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        for variant in (image, cv2.flip(image, 1)):
            faces = engine.detect(variant)
            if len(faces) == 1:
                names.append(path.parent.name)
                vectors.append(engine.embed(variant, faces[0]))
    if not names:
        raise SystemExit("No usable faces in dataset/. Run capture.py first.")
    np.savez(EMBEDDINGS, names=np.array(names), vectors=np.array(vectors))
    print(f"Saved {len(names)} embeddings for {len(set(names))} people.")


if __name__ == "__main__":
    main()
