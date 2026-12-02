"""Create small synthetic test videos (plumbing tests only - they are NOT fencing footage).

A still photo of a person is slid sideways to fake body travel, so the pipeline (OpenCV ->
MediaPipe -> movement logic -> database -> pages) can be exercised without real fencing video.
Usage: python -m tests.make_test_videos path/to/person_photo.jpg
"""
import os, sys
import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "media")


def writer(name, size, fps=30):
    os.makedirs(OUT, exist_ok=True)
    return cv2.VideoWriter(os.path.join(OUT, name), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def main(photo):
    img = cv2.imread(photo)
    h, w = img.shape[:2]
    # 1) person slides to the right after 1 s of standing still (4 s total)
    vw = writer("slide_right.mp4", (w, h))
    for i in range(120):
        t = i / 30
        dx = 0 if t < 1.0 else int(min((t - 1.0) / 1.0, 1.0) * 160)
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        vw.write(cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT))
    vw.release()
    # 2) no athlete: plain dark frames
    vw = writer("no_athlete.mp4", (w, h))
    for _ in range(90):
        vw.write(np.full((h, w, 3), 25, np.uint8))
    vw.release()
    # 3) too short (0.3 s)
    vw = writer("too_short.mp4", (w, h))
    for _ in range(9):
        vw.write(img)
    vw.release()
    # 4) corrupted + empty + wrong type
    with open(os.path.join(OUT, "corrupted.mp4"), "wb") as fh:
        fh.write(os.urandom(50_000))
    open(os.path.join(OUT, "empty.mp4"), "wb").close()
    with open(os.path.join(OUT, "notes.txt"), "w") as fh:
        fh.write("not a video")
    print("created in", OUT, os.listdir(OUT))


if __name__ == "__main__":
    main(sys.argv[1])
