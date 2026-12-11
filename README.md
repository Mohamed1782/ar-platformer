# AR Platformer — Computer Vision Project

Real objects on a table become platforms; a virtual character runs and jumps on them
on the laptop screen (video see-through AR). Pure OpenCV, runs on CPU.

## Setup
```bash
pip install opencv-python numpy
python ar_platformer.py            # webcam 0
python ar_platformer.py --source 1 # phone camera via DroidCam / Iriun
```

**Start with the table EMPTY** (first frame = background), then place books / cups / boxes.
Press `b` any time to re-capture the background.

Controls: `a`/`d` run, `w`/space jump, `s` stop, `e` switch method, `m` mask overlay,
`f` freeze detection, `r` reset, `q` quit.

## Rules for good results
- Camera fixed (tripod / stack of books). Don't touch it after capturing the background.
- Plain-coloured table, steady lighting (no window light changing).
- Objects should contrast with the table colour.

## Experiments (for the paper)
1. Record ONE test video (~20 s) with the fixed camera: empty table for 1–2 s, then place
   objects one by one, then move your hand in and out.
2. Run all four configurations on the same video (reproducible):
```bash
for m in bg edge; do for a in 1.0 0.3; do
  python ar_platformer.py --source test.mp4 --method $m --alpha $a \
         --headless --auto-run --log ${m}_$a.csv
done; done
python analyze.py bg_1.0.csv bg_0.3.csv edge_1.0.csv edge_0.3.csv
```
3. Accuracy (optional but strong): pick ~10 frames, draw the true top edges by hand
   (any paint tool, white on black), compare with the detected top edges (IoU / precision / recall).

Metrics: detection time, FPS, mask flicker %, ground jitter (px).

## Running on GitHub Codespaces (no camera, no window)
Codespaces is a cloud machine: it can't see your phone's camera and can't open a window.
Use a recorded video instead:
```bash
pip install -r requirements.txt        # headless OpenCV (no libGL needed)
python ar_platformer.py --source test.mp4 --headless --auto-run --out out.mp4
```
Then download `out.mp4` (right-click in the file explorer → Download) and watch it.
On the laptop with a webcam use `pip install opencv-python` instead (it has the window support).
