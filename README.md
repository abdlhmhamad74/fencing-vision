# Fencing Vision

A university-level web app that analyses an uploaded **foil fencing video** after upload:
movement recognition (advance / retreat / lunge-attack), offensive-vs-defensive category,
a preliminary technique assessment (Correct / Needs Improvement / Unable to Evaluate) and reaction time in ms.

Stack: Python, Flask, OpenCV, MediaPipe Pose, scikit-learn, SQLite, plain HTML/CSS/JS. Runs locally on Windows, CPU only.

## 1. Windows setup (once)
1. Install **Python 3.11** (64-bit) from python.org, tick **"Add python.exe to PATH"**. (3.9-3.12 work.)
2. Open the project folder and double-click `setup_windows.bat` (or run manually):
   ```
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Run the website: double-click `run_windows.bat`, or `python app.py`, then open http://127.0.0.1:5000

The trained model (`models/`) and reference rules are already included, so the site works immediately.

## 2. Using the website
Home -> **Analyze** -> choose a video (MP4/H.264 previews best; the fencer should face left or right, whole body visible, still camera, one fencer) -> pick the facing direction if you know it -> **Analyze video** -> processing page shows real progress -> results page. **History** lists every analysis and reopens it. **About** shows model metrics and limits. **Rules** edits the reference ranges.

Reaction time: on the results page play the video, pause on the opponent's action, click *Mark opponent action*, pause on the fencer's response, click *Mark player response*, then *Calculate*. Values outside 100-1500 ms are rejected as "Unavailable".

## 3. Train the model yourself (optional)
```
python datasets\download_mfad.py        # downloads MFAD (~90 MB) into datasets\raw\MFAD
python -m training.prepare_data         # skeletons -> features
python -m training.train_model          # subject-wise split, compares models, saves model + metrics
python -m training.evaluate_model       # re-scores on the 6 held-out fencers
python -m training.derive_reference_rules          # attack gate (add --force to also rebuild reference_rules.json)
python datasets\download_mit_videos.py  # optional: real fencing demo videos to try the website
```
See `DATASET_SOURCES.md` for licences. MFAD has no licence file, so it is not bundled.

## 4. Tests
```
python -m tests.test_core_replay        # real MFAD motion through the analysis core
python -m tests.make_test_videos any_photo_of_a_person.jpg
python -m tests.test_app_e2e            # website end to end: valid, empty, invalid, corrupted, no athlete, missing model, reaction time, history
```

## 5. Results (honest)
Attack-type model (MFAD, split by fencer: 16 train / 5 validation / 6 test fencers, no sample leakage):

| | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|---|
| Logistic regression (selected on validation) | **62.6%** | 0.65 | 0.65 | 0.65 |
| Majority-class baseline | 36.0% | 0.12 | 0.33 | 0.18 |

Random forest scored about the same on validation (F1 0.63 vs 0.64), so the simpler model was kept. 5-fold leave-fencers-out macro-F1: 0.66 +/- 0.04.
Per class (test): fleche F1 0.92; lunge 0.57; one-step lunge 0.45 (these two are often confused: 49 of 82 one-step lunges predicted as lunge). Confusion matrix: `models/confusion_matrix.png`.

Attack gate: 94% of MFAD attacks pass it. Its false-positive rate on advances/retreats is **not measured** (no such data downloaded).

## 6. What is real and what is not
- **Trained with real data:** only the attack-type classifier (lunge / one-step lunge / fleche), on Kinect skeletons.
- **Rule-based (not trained):** advance/retreat (body travel along the facing direction), the attack gate, offensive/defensive, performance rules. Lunge ranges come from elite MFAD fencers; advance/retreat ranges are unvalidated starter values.
- **Not supported:** parry (needs blade tracking). The opponent is not tracked (MediaPipe follows one person), so automatic reaction time is experimental and often "Unavailable".
- **Not validated:** the Kinect-trained model applied to MediaPipe skeletons, and the whole video pipeline on real fencing footage - I had no fencing video in the build environment. Please try the MIT clips.
- Footwork alone never decides Offensive/Defensive: an advance is "Uncertain" unless followed by an attack; a retreat is "Defensive" only after a marked/detected opponent action; a backward move right after a lunge is treated as recovery.

## 7. Project layout
```
app.py  config.py  reference_rules.json  requirements.txt  DATASET_SOURCES.md
database/database.py        SQLite
services/                   pose_detector, video_processor, feature_extractor,
                            movement_classifier, performance_evaluator, reaction_time
training/                   prepare_data, train_model, evaluate_model, derive_reference_rules
datasets/                   download scripts; raw/ and processed/
models/                     trained model, metrics.json, confusion matrix, attack_gate.json
templates/  static/         pages, CSS, JS (no internet needed)
tests/
```

## 8. Troubleshooting
- *Video will not play in the browser:* the analysis still works; convert with `ffmpeg -i in.mov -c:v libx264 out.mp4`.
- *"Athlete not clearly visible":* film the whole body from the side, better light, less than 2 minutes.
- *MediaPipe import error:* use Python 3.9-3.12 64-bit and the pinned requirements.
- *Port 5000 busy:* change `port=5000` at the bottom of `app.py`.
- Processing takes roughly 1-3x the video length on a normal laptop.

## 9. Suggested demo for instructors
Home -> upload an MIT `lunge` clip -> watch the real progress stages -> results (category, movement, assessment, angle observations, landmark frames, timeline chart) -> mark reaction time -> History -> reopen -> About (model metrics and limits) -> Rules (editable references).
