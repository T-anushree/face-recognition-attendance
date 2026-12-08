"""Accuracy on photos NOT used for enrolment: test_images/<name>/*.jpg
Put people who are not enrolled in test_images/Unknown/."""
import cv2

from face_utils import ROOT, FaceEngine, identify, load_embeddings


def main():
    names, vectors = load_embeddings()
    engine, correct, total = FaceEngine(), 0, 0
    for path in sorted((ROOT / "test_images").glob("*/*")):
        image = cv2.imread(str(path))
        if image is None:
            continue
        faces = engine.detect(image)
        predicted = "No face"
        if len(faces):
            largest = max(faces, key=lambda f: f[2] * f[3])
            predicted, _ = identify(engine.embed(image, largest), names, vectors)
        total += 1
        correct += predicted == path.parent.name
        if predicted != path.parent.name:
            print(f"Wrong: {path.name} expected {path.parent.name}, got {predicted}")
    if not total:
        raise SystemExit("Add photos to test_images/<name>/ first.")
    print(f"Accuracy: {correct}/{total} = {correct / total:.1%}")


if __name__ == "__main__":
    main()
