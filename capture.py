"""Capture face photos from the webcam: python capture.py "Name" """
import sys

import cv2

from face_utils import ROOT, FaceEngine


def main():
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python capture.py "Name"')
    folder = ROOT / "dataset" / sys.argv[1]
    folder.mkdir(parents=True, exist_ok=True)
    engine, camera = FaceEngine(), cv2.VideoCapture(0)
    count = len(list(folder.glob("*.jpg")))
    print("Press SPACE to save a photo, Q to quit.")
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        view = frame.copy()
        faces = engine.detect(frame)
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.imshow("Capture", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" ") and len(faces) == 1:
            count += 1
            cv2.imwrite(str(folder / f"{count:03d}.jpg"), frame)
            print("Saved", count)
        elif key == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
