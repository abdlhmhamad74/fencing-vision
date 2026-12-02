# Dataset sources and honest status

Researched on 1 Dec 2026. Rules followed: only genuine fencing data, no fabricated samples or labels,
licence checked before use, originals kept in `datasets/raw/`, derived files in `datasets/processed/`,
nothing uploaded anywhere.

| | Dataset | Used for training? |
|---|---|---|
| A | AGH Fencing Footwork Dataset (FFD) | No - not downloaded |
| B | MFAD (Shenzhen Univ.) | **Yes - the only training data** |
| C | MIT OCW PE.740 Fencing videos | No labels - for testing the website |
| D | Touche list + AGH 2024 paper | No - research leads |

---
## A. Fencing Footwork Dataset (FFD) - AGH University, Krakow
- **Source:** https://home.agh.edu.pl/~fmal/ffd/  (same page you listed as galaxy.agh.edu.pl)
- **Samples:** 10 fencers, 652 samples (count from the FenceNet paper, arXiv 2204.09434)
- **Classes:** step forward, step backward, rapid lunge, incremental-speed lunge, lunge with waiting, jumping-sliding lunge
- **Format:** Kinect skeleton `*_Body.mat` (n x 161: timestamp + 20 joints x 8 values), depth `*_Depth.avi`, IMU `*_IMU.mat`, `*_Rot.mat`. **No RGB video** - depth files are not ordinary camera video and are not treated as such.
- **Licence:** none stated on the page. Treat as "all rights reserved"; contact the author (fmal@agh.edu.pl) before reuse.
- **Download status:** NOT downloaded. The page links a Google Drive archive (~1 GB zipped, >30 GB unzipped), which was not reachable from the build environment and is far larger than a laptop project needs.
- **Use here:** none. It is the best candidate for a future skeleton-based advance/retreat classifier (it has step-forward / step-backward labels), see Limitations.
- **Limitations:** Kinect 20-joint skeleton (different from MediaPipe), no RGB, footwork only, 10 fencers.

## B. MFAD - Multimodal Fencing Action Dataset
- **Source:** https://github.com/EMRGSZU/MFAD
- **Samples:** 928 sequences from 27 fencers (329 lunge, 324 one-step-forward lunge, 275 fleche). 927 used: one 11-frame sequence is too short for a movement curve and was skipped.
  - Note: your brief called the third class "Jump"; the dataset README names it **fleche** (running attack).
  - Skill levels in the file names: amateur 131, sub-elite 480, elite 317 (316 after the skipped file).
- **Format:** `skeleton/*.npy` arrays of shape (frames, 18 joints, 3) in a COCO-18 layout (millimetres, camera coordinates, camera in front of the fencer; depth axis is the direction of the attack); `sensor/` IMU text files (wrist + both insoles) - not used.
  - File name = `level_pSubject_actionClass_repetition`, e.g. `3_p12_a1_4`.
- **Licence:** **no LICENSE file** in the repository (checked the file list and README). Without a licence the default is "all rights reserved". It is therefore used **locally for this coursework only**, is **not included** in the delivered project, and is fetched by `datasets/download_mfad.py`. If you publish the project, ask the authors (EMRGSZU) for permission.
- **Download status:** downloaded successfully (about 91 MB).
- **Use here:** trains the attack-type classifier (lunge / one-step forward lunge / fleche), derives the "attack gate" thresholds and the default **lunge** reference ranges (5th-95th percentile of elite fencers).
- **Limitations:**
  - Every MFAD action is an **attack**. It contains no defensive actions, no advance/retreat, no parry and no "incorrect technique" labels, so it can NOT teach offensive-vs-defensive classification.
  - Kinect skeletons (frontal view, mm) vs MediaPipe skeletons from phone video: handled by using only 3D joint angles and time-normalised curves, but the transfer is **not validated** on real fencing video.
  - Frame rate assumed 100 fps (per README), not verified per file; no feature uses absolute time.
  - 27 fencers only; test = 6 unseen fencers, so scores have wide uncertainty.

## C. MIT OpenCourseWare PE.740 Fencing (Spring 2007)
- **Source:** https://ocw.mit.edu/courses/pe-740-fencing-spring-2007/pages/video/
- **Samples:** 25 demonstration MP4 links: advance, multiple advances, retreat, multiple retreats, jump forward/back, advance lunge, jump lunge, group footwork, simple thrust (+ advance / lunge / advance lunge / jump lunge), parry 4 + riposte. Individual and group (several people) versions.
- **Format:** MP4 (220k encodes), hosted on archive.org.
- **Licence:** Creative Commons **BY-NC-SA 4.0** (footer of the OCW page) - non-commercial, attribution, share-alike. Credit: MIT OpenCourseWare, PE.740 Fencing, Prof. Jaroslav Koniusz.
- **Download status:** permitted, but archive.org was not reachable from the build environment, so nothing was downloaded. `datasets/download_mit_videos.py` downloads 12 relevant clips on your computer.
- **Use here:** **not training data** - the clips have no frame-level labels (the title of the clip is the only label). Use them to try the website (e.g. `step_forward`, `step_back`, `lunge`).
- **Limitations:** not foil-specific competition footage, several clips show groups (MediaPipe tracks one person), low resolution, would need manual segmentation and labelling to become a supervised set.

## D. Additional research
### D1. Touche-Fencing-AI-Datasets (https://github.com/lisuh/Touche-Fencing-AI-Datasets, list last researched 20 Jun 2026)
A curated list, not a dataset itself. Most relevant entries (none downloaded):
| Entry | What it has | Why not used |
|---|---|---|
| d-mali/fie-epee-moves-clasificator | 130 clips, 7 classes (fleche, jump, direct lunge, jumping lunge, squat, step backward, step forward) + point tracks | **Epee** not foil, no licence found, FIE broadcast footage (copyright) |
| CMU touch-detection / score-light sets (Hugging Face) | image + time-series labels for scoring lights, one card states MIT | Touch events, not movement; unnecessary for this scope |
| FACTS (arXiv 2412.16454) | 6,400 fencing clips, attack / riposte / counter-attack / remise | Paper says public, but no working download URL was found |
| FERA (arXiv 2509.18527) | 598 pose files, 11 move labels, foil referee assistant | Release claimed, no download link found |
| RT-Fencing (GitHub, MIT code) | pipeline + Google-Drive files, CC-NC YouTube source | Not a packaged dataset |
| UCF101 / HMDB51 | generic "Fencing" action class | Not movement-level, generic sport data |

### D2. "Automatic Assessment of Skill and Performance in Fencing Footwork" (Malawski, Krupa, Kapela - VISAPP 2024)
- https://www.scitepress.org/Papers/2024/125776/125776.pdf - the paper is CC BY-NC-ND 4.0.
- It describes an own dataset with 28 incorrect-execution variants plus correct variants and action sequences, recorded with fencing coaches. **I did not find a public download link** in the paper text I could access, so it is treated as **not publicly available** (not assumed). To get it, e-mail the authors (AGH, Krakow).

---
## What this means for the project
| Requirement | Data situation | What was built |
|---|---|---|
| Attack type | MFAD (real, labelled) | trained classifier + honest metrics |
| Advance / retreat | no labelled data downloaded | rule-based from body travel + facing direction (untrained) |
| Offensive / Defensive | no labelled data exists | evidence-based rules; "Uncertain" otherwise |
| Parry | needs blade information | **not supported**, clearly stated |
| Correct / Needs Improvement | MFAD elite statistics for lunge only | editable reference ranges; advance/retreat are unvalidated starter values |
| Reaction time | no annotated data | manual marking + experimental auto detector + "Unavailable" |
