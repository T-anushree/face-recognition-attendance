"""Live recognition. Marks each person once per day in attendance.csv."""
import csv
from datetime import datetime

import cv2

from face_utils import ROOT, FaceEngine, identify, load_embeddings

LOG = ROOT / "attendance.csv"


def already_marked(name, day):
    if not LOG.exists():
        return False
    with LOG.open(newline="") as file:
        return any(row[:2] == [name, day] for row in csv.reader(file))


def mark(name):
    now = datetime.now()
    day = now.date().isoformat()
    if already_marked(name, day):
        return
    new_file = not LOG.exists()
    with LOG.open("a", newline="") as file:
        writer = csv.writer(file)
        if new_file:
            writer.writerow(["name", "date", "time"])
        writer.writerow([name, day, now.strftime("%H:%M:%S")])
    print("Attendance marked:", name)


def main():
    names, vectors = load_embeddings()
    engine, camera = FaceEngine(), cv2.VideoCapture(0)
    streak = {}  # require several consecutive frames before marking
    while True:
        ok, frame = camera.read()
        if not ok:
            break
        seen = set()
        for face in engine.detect(frame):
            name, score = identify(engine.embed(frame, face), names, vectors)
            x, y, w, h = face[:4].astype(int)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} {score:.2f}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if name != "Unknown":
                seen.add(name)
        streak = {name: streak.get(name, 0) + 1 for name in seen}
        for name, frames in streak.items():
            if frames == 5:
                mark(name)
        cv2.imshow("Attendance (Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
