# AR Platformer — Project Summary

**Course:** Computer Vision  
**Deliverables:** working implementation + research paper based on public research  
**Deadline at time of planning:** 2 days (from 11 Dec 2026)  
**Repository:** https://github.com/Mohamed1782/ar-platformer

---

## 1. Idea and how it evolved

| Stage | Idea | Why it changed |
|---|---|---|
| Inspiration | A Reddit AR video: a **projector** shows characters that jump on real shelves, books and toys | No projector available |
| Option A (dropped) | Projector-camera (procam) system with Gray-code structured-light calibration (RoomAlive-style) | Needs a projector |
| **Final** | **Video see-through AR**: a camera looks at the real scene, and the laptop screen shows the live video with a virtual character running and jumping on real objects | Works with a webcam or a phone video, and is pure OpenCV on CPU |

**Concept:** "Build your level with real objects." Books, cups, boxes (and even your hand) become platforms.

**Explicit decision:** no Unity/ARCore/ARKit. The CV pipeline is written by hand in OpenCV so there is something real to research and measure.

---

## 2. Pipeline

1. **Capture:** webcam, or a phone video (portrait is supported).
2. **Platform extraction.** There are two methods; comparing them is the research contribution.
   - **`bg`:** background subtraction in LAB space against an image of the empty scene, then morphology and removal of small blobs.
   - **`edge`:** Canny edges, then the probabilistic Hough transform, keeping near-horizontal lines (±6°).
3. **Temporal smoothing:** an EMA on the platform mask (`--alpha`, where 1.0 means off).
4. **Game:** a 2D platformer in image coordinates, with gravity, jumping, one-way thin platforms, tall obstacles acting as walls, a small step-up, coins and a score.
5. **Render:** the mask overlay, walkable top edges in green, coins, the player and a HUD.

---

## 3. Files in the repo

| File | Purpose |
|---|---|
| `ar_platformer.py` | The game and the CV pipeline. Flags: `--source`, `--method bg\|edge`, `--alpha`, `--bg`, `--log`, `--headless`, `--auto-run`, `--out`, `--max-frames` |
| `analyze.py` | Turns the experiment CSVs into a results table (Markdown and `results.csv`) |
| `README.md` | Setup, controls, experiment commands, how to run on Codespaces |
| `requirements.txt` | `opencv-python-headless`, `numpy` (use `opencv-python` on a laptop that needs a window) |
| `test.mp4` | First real test video (phone, portrait) |
| `demo/ar_demo_edge.mp4` | Rendered output of the game on `test.mp4` (edge method) |

**Controls:** `b` background · `a`/`d` run · `w`/space jump · `s` stop · `e` switch method · `m` mask · `f` freeze · `r` reset · `q` quit

---

## 4. Bugs found on the real video (already fixed)

- The portrait video was being stretched to landscape. The code now keeps the aspect ratio (540×960).
- The auto-run player stood still, because its direction was reset after the portrait switch.
- Thin Hough lines acted as walls and trapped the player. Now only **tall** obstacles block, and thin lines are one-way platforms.
- The player got stuck at the screen edges. It now bounces back.
- Coins spawned inside objects that appeared later. They are now removed and respawned elsewhere.

---

## 5. Preliminary results (`test.mp4`, CPU)

| Method | α | Detect (ms) | FPS | Flicker % |
|---|---|---|---|---|
| edge | 1.0 | 17.0 | 49.6 | 2.17 |
| edge | 0.3 | 17.7 | 47.8 | **0.98** |
| bg | 1.0 | 13.6 | 60.1 | 0.30 |
| bg | 0.3 | 14.3 | 57.2 | 0.21 |

- **Valid finding:** EMA smoothing cut the edge-method flicker by about 55% (2.17% → 0.98%) for less than 1 ms of extra cost.
- **Not valid:** the `bg` numbers. `test.mp4` has no empty-scene phase, so background subtraction only picks up hand shake. **Do not put these numbers in the paper.**

---

## 6. Next steps (not done yet)

1. **Record `test2.mp4` properly:**
   - phone fixed on a stand, not held in the hand
   - about 3 s of the empty table
   - add a book, then a box, then a cup, one at a time
   - move a hand in and out at the end
   - plain table and steady lighting
2. Run the 4 configurations, then `analyze.py`:
   ```bash
   for m in bg edge; do for a in 1.0 0.3; do
     python ar_platformer.py --source test2.mp4 --method $m --alpha $a \
            --headless --auto-run --log ${m}_$a.csv --out out_${m}_$a.mp4
   done; done
   python analyze.py bg_1.0.csv bg_0.3.csv edge_1.0.csv edge_0.3.csv
   ```
3. *(Optional, strong)* Hand-annotate the true top edges on about 10 frames, then report IoU, precision and recall for each method.
4. Run a **live demo on a laptop webcam** before submission. Codespaces cannot reach a camera or open a window.
5. Write the paper (see below).

---

## 7. Research paper plan (IEEE template)

**Structure:**
1. Abstract
2. Introduction
3. Related Work
4. Method (the pipeline above)
5. Experiments (bg vs edge, with and without EMA: FPS, detection time, flicker, ground jitter, optional IoU)
6. Results & Discussion
7. Limitations
8. Conclusion & Future Work

**Limitations to state honestly:**
- the camera must stay fixed
- `bg` needs an empty-scene frame first
- `edge` is sensitive to texture and pattern (for example the patterned sofa and wood grain)
- lighting changes break background subtraction

**Future work:**
- camera tracking with ORB + RANSAC homography or Lucas–Kanade optical flow, so the camera can move
- monocular depth (MiDaS) for platform detection
- a real projector-camera version (spatial AR)

**Core references:**
- Canny, *A Computational Approach to Edge Detection*, 1986
- Duda & Hart, *Use of the Hough Transformation to Detect Lines and Curves in Pictures*, 1972 (Matas et al. 2000 for the probabilistic Hough transform)
- Zivkovic, *Improved Adaptive Gaussian Mixture Model for Background Subtraction*, 2004 (background-subtraction context)
- Kalman, *A New Approach to Linear Filtering and Prediction Problems*, 1960 (smoothing context)
- Jones et al., *RoomAlive*, UIST 2014, and *IllumiRoom*, CHI 2013 (inspiration: projected AR games)
- Bimber & Raskar, *Spatial Augmented Reality*, 2005
- Azuma, *A Survey of Augmented Reality*, 1997
- Future work: Rublee et al., *ORB*, 2011; Fischler & Bolles, *RANSAC*, 1981; Lucas & Kanade, 1981; Ranftl et al., *MiDaS*, 2020

> Verify every citation's details (year, venue) before submitting.

---

## 8. Key lessons / mentor notes

- Build the MVP with a fixed camera first. Camera motion is the stretch goal and the future work.
- The experiment matters more than the game graphics. Same input video, several configurations, measured numbers.
- Every team member must be able to explain their part line by line (Hough, EMA, background subtraction, collision). Failing to answer in the discussion is worse than a buggy demo.
