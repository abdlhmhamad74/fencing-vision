"""Download the MFAD skeleton dataset (GitHub: EMRGSZU/MFAD, ~90 MB) into datasets/raw/MFAD.

Works on Windows without git installed (uses a ZIP download).
NOTE: the repository has no LICENSE file. We only use it locally for a university project,
we never re-upload or redistribute it. See DATASET_SOURCES.md.
"""
import io, os, shutil, sys, urllib.request, zipfile

URL = "https://github.com/EMRGSZU/MFAD/archive/refs/heads/main.zip"
HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "raw", "MFAD")


def main():
    if os.path.isdir(os.path.join(DEST, "skeleton")):
        print("MFAD already present:", DEST)
        return
    os.makedirs(os.path.join(HERE, "raw"), exist_ok=True)
    print("Downloading", URL, "...")
    with urllib.request.urlopen(URL, timeout=120) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(os.path.join(HERE, "raw"))
    extracted = os.path.join(HERE, "raw", "MFAD-main")
    shutil.move(extracted, DEST)
    n = len([f for f in os.listdir(os.path.join(DEST, "skeleton")) if f.endswith(".npy")])
    print(f"Done. {n} skeleton files in {DEST}")


if __name__ == "__main__":
    sys.exit(main())
