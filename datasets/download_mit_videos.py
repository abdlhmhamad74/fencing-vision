"""Download MIT OpenCourseWare PE.740 Fencing demonstration videos (Dataset C).

License: CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/) - free for
non-commercial educational use with attribution. Source page:
https://ocw.mit.edu/courses/pe-740-fencing-spring-2007/pages/video/
The files are hosted on archive.org. Each file is a few MB (220k encodes).

These videos are NOT labelled training data. They are real fencing footage that you can
upload to the website to try the pipeline (advance, retreat, lunge, parry demos).
"""
import os, sys, urllib.request

BASE = "http://www.archive.org/download/MITPE.740S06/"
FILES = [
    "step_forward-220k_512kb.mp4", "step_back-220k_512kb.mp4",
    "three_steps_forward_group-220k_512kb.mp4", "two_steps_back_group-220k_512kb.mp4",
    "jump_forward_jump_back-220k_512kb.mp4", "advance_lunge_group-220k_512kb.mp4",
    "jumpe_lunge-220k_512kb.mp4", "simple_thrust_with_advance-220k_512kb.mp4",
    "lunge-220k_512kb.mp4", "advance_lunge-220k_512kb.mp4", "jump_lunge-220k_512kb.mp4",
    "parry_4_repost-220k_512kb.mp4",
]
DEST = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw", "mit_ocw")


def main():
    os.makedirs(DEST, exist_ok=True)
    for name in FILES:
        out = os.path.join(DEST, name)
        if os.path.exists(out):
            print("skip", name)
            continue
        try:
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name, out)
        except Exception as exc:  # network problems must not stop the script
            print("  FAILED:", exc)
    print("Saved to", DEST, "- credit: MIT OpenCourseWare, CC BY-NC-SA 4.0")


if __name__ == "__main__":
    sys.exit(main())
