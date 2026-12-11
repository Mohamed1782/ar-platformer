#!/usr/bin/env python3
"""
AR Platformer - video see-through augmented reality with OpenCV.

Real objects placed on a table (books, cups, boxes, even your hand) are detected
by the camera and turned into platforms. A virtual character runs and jumps on
them, rendered on top of the live camera feed.

Two platform-extraction methods (for the paper's comparison experiment):
  bg   : background subtraction against an image of the empty scene (LAB colour diff)
  edge : Canny edges + probabilistic Hough transform, keeping near-horizontal lines

Temporal smoothing: exponential moving average (EMA) on the platform mask.
  --alpha 1.0 disables smoothing (raw per-frame detection).

Controls (window mode):
  b      capture background (do this with the table EMPTY)
  a / d  run left / right       s  stop
  w / space  jump               r  reset player
  e      switch method (bg <-> edge)
  m      toggle mask overlay    f  freeze / unfreeze detection
  q / Esc  quit

Examples:
  python ar_platformer.py                         # webcam 0
  python ar_platformer.py --source 1              # second camera (e.g. DroidCam)
  python ar_platformer.py --source test.mp4 --method edge --log edge.csv --headless
  python ar_platformer.py --source test.mp4 --headless --auto-run --out out.mp4   # no screen (Codespaces)
"""
import argparse
import csv
import random
import time

import cv2
import numpy as np

W, H = 960, 540  # processing / display resolution


# --------------------------------------------------------------------------- #
# Platform detectors
# --------------------------------------------------------------------------- #
class BgDetector:
    """Background subtraction in LAB space. Robust, needs an empty-scene image."""

    name = "bg"

    def __init__(self, thresh=28, min_area=600):
        self.bg = None
        self.thresh = thresh
        self.min_area = min_area
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    @staticmethod
    def _prep(frame):
        return cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB), (7, 7), 0)

    def set_background(self, frame):
        self.bg = self._prep(frame)

    def detect(self, frame):
        if self.bg is None:
            return np.zeros(frame.shape[:2], np.uint8)
        diff = cv2.absdiff(self._prep(frame), self.bg)
        l, a, b = cv2.split(diff)
        # Down-weight lightness so soft shadows / exposure drift matter less.
        d = cv2.max(cv2.max(l // 2, a * 2), b * 2)
        _, mask = cv2.threshold(d, self.thresh, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.k_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.k_close)
        # Drop small blobs (noise).
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros(n, np.uint8)
        keep[1:][stats[1:, cv2.CC_STAT_AREA] >= self.min_area] = 255
        return keep[labels]


class EdgeDetector:
    """Canny + Hough. No background needed, but sensitive to texture."""

    name = "edge"

    def __init__(self, max_angle_deg=6, thickness=8):
        self.max_slope = np.tan(np.radians(max_angle_deg))
        self.thickness = thickness

    def set_background(self, frame):
        pass  # not used

    def detect(self, frame):
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        edges = cv2.Canny(gray, 60, 160)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=50,
                                minLineLength=50, maxLineGap=12)
        mask = np.zeros(frame.shape[:2], np.uint8)
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if x1 == x2:
                    continue
                if abs((y2 - y1) / (x2 - x1)) <= self.max_slope:
                    cv2.line(mask, (x1, y1), (x2, y2), 255, self.thickness)
        return mask


class Smoother:
    """EMA over masks: acc = alpha*new + (1-alpha)*acc ; solid = acc > 0.5"""

    def __init__(self, alpha):
        self.alpha = alpha
        self.acc = None

    def __call__(self, mask):
        m = mask.astype(np.float32) / 255.0
        if self.acc is None or self.alpha >= 1.0:
            self.acc = m
        else:
            cv2.accumulateWeighted(m, self.acc, self.alpha)
        return (self.acc > 0.5).astype(np.uint8) * 255

    def reset(self):
        self.acc = None


# --------------------------------------------------------------------------- #
# Game
# --------------------------------------------------------------------------- #
class Player:
    W, H = 26, 38
    GRAVITY = 1900.0
    SPEED = 230.0
    JUMP_V = -900.0  # ~210 px jump height
    STEP_UP = 14  # max pixels climbed automatically when walking

    def __init__(self):
        self.reset()

    def reset(self):
        self.x, self.y = W * 0.3, 40.0  # y = feet; spawns at top and falls
        self.vy = 0.0
        self.dir = 0
        self.on_ground = False
        self.blocked = False

    auto_jump = False

    # --- collision helpers (solid is HxW uint8, 255 = platform) ------------ #
    def _cols(self, x):
        x0 = int(max(0, x - self.W / 2 + 4))
        x1 = int(min(W, x + self.W / 2 - 4))
        return x0, x1

    def _feet_solid(self, solid, x, y):
        y = int(y)
        if y < 0 or y >= H:
            return False
        x0, x1 = self._cols(x)
        return bool(solid[y, x0:x1].any())

    def _body_blocked(self, solid, x, feet_y):
        top = int(max(0, feet_y - self.H))
        bot = int(max(0, feet_y - self.STEP_UP))
        if bot <= top:
            return False
        x0, x1 = self._cols(x)
        # Only a TALL obstacle is a wall; thin platforms (e.g. Hough lines) can be
        # walked under/through, like one-way platforms in classic platformers.
        rows = solid[top:bot, x0:x1].any(axis=1)
        return int(rows.sum()) >= 0.6 * (bot - top)

    def jump(self):
        if self.on_ground:
            self.vy = self.JUMP_V
            self.on_ground = False

    def update(self, solid, dt):
        # Horizontal movement with wall blocking and small step-up.
        if self.dir:
            nx = float(np.clip(self.x + self.dir * self.SPEED * dt,
                               self.W / 2, W - self.W / 2))
            self.blocked = self._body_blocked(solid, nx, self.y)
            if not self.blocked:
                self.x = nx
            at_edge = nx <= self.W / 2 or nx >= W - self.W / 2
            if at_edge or (self.blocked and not self.auto_jump):
                self.dir = -self.dir  # bounce off walls / screen edges
            elif self.blocked:
                self.jump()  # auto mode: try to climb over the obstacle
        # Vertical: gravity, one-way platforms (land only while falling).
        self.vy += self.GRAVITY * dt
        ny = self.y + self.vy * dt
        self.on_ground = False
        if self.vy >= 0:
            for yy in range(int(self.y), int(ny) + 1):
                if self._feet_solid(solid, self.x, yy):
                    ny, self.vy, self.on_ground = float(yy), 0.0, True
                    break
        self.y = ny
        if self.y >= H - 1:
            self.y, self.vy, self.on_ground = H - 1.0, 0.0, True
        # If an object appeared under / inside the player, push up onto its top.
        k = 0
        while self._feet_solid(solid, self.x, self.y - 1) and k < 40:
            self.y -= 1
            k += 1
        if k:
            self.vy, self.on_ground = 0.0, True

    def draw(self, img):
        x0, y0 = int(self.x - self.W / 2), int(self.y - self.H)
        x1, y1 = int(self.x + self.W / 2), int(self.y)
        cv2.rectangle(img, (x0, y0), (x1, y1), (40, 40, 230), -1, cv2.LINE_AA)
        cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 2, cv2.LINE_AA)
        ex = int(self.x + (5 if self.dir >= 0 else -5))
        cv2.circle(img, (ex - 5, y0 + 11), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (ex + 5, y0 + 11), 3, (255, 255, 255), -1, cv2.LINE_AA)


class Coins:
    def __init__(self, n=5):
        self.n = n
        self.items = []
        self.score = 0

    def update(self, solid, player):
        # Coins swallowed by a newly placed object get removed (and respawn elsewhere).
        self.items = [(x, y) for x, y in self.items if not solid[y, x]]
        while len(self.items) < self.n:
            for _ in range(50):
                x, y = random.randint(30, W - 30), random.randint(60, H - 60)
                if not solid[y, x]:
                    self.items.append((x, y))
                    break
            else:
                break
        cx, cy = player.x, player.y - player.H / 2
        keep = []
        for x, y in self.items:
            if (x - cx) ** 2 + (y - cy) ** 2 < 28 ** 2:
                self.score += 1
            else:
                keep.append((x, y))
        self.items = keep

    def draw(self, img):
        for x, y in self.items:
            cv2.circle(img, (x, y), 10, (0, 215, 255), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), 10, (0, 140, 200), 2, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def top_edges(solid):
    """Pixels that are solid with free space directly above = walkable surfaces."""
    above = np.zeros_like(solid)
    above[1:] = solid[:-1]
    return cv2.bitwise_and(solid, cv2.bitwise_not(above))


def render(frame, solid, player, coins, show_mask, hud):
    out = frame.copy()
    if show_mask:
        tint = np.zeros_like(out)
        tint[solid > 0] = (255, 120, 0)
        out = cv2.addWeighted(out, 1.0, tint, 0.35, 0)
    edges = cv2.dilate(top_edges(solid), np.ones((3, 3), np.uint8))
    out[edges > 0] = (0, 255, 0)
    coins.draw(out)
    player.draw(out)
    for i, line in enumerate(hud):
        cv2.putText(out, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, line, (10, 24 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main():
    global W, H
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera index or video file")
    ap.add_argument("--method", choices=["bg", "edge"], default="bg")
    ap.add_argument("--alpha", type=float, default=0.3,
                    help="EMA smoothing factor (1.0 = no smoothing)")
    ap.add_argument("--bg", default=None,
                    help="image of the empty scene (default: first frame)")
    ap.add_argument("--log", default=None, help="write per-frame metrics to CSV")
    ap.add_argument("--headless", action="store_true", help="no window (experiments)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="save the rendered game to a video file (e.g. out.mp4)")
    ap.add_argument("--auto-run", action="store_true",
                    help="player runs and jumps by itself (for demos/experiments)")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source {args.source}")

    detectors = {"bg": BgDetector(), "edge": EdgeDetector()}
    det = detectors[args.method]
    smoother = Smoother(args.alpha)
    player, coins = Player(), Coins()
    if args.auto_run:
        player.dir = 1
        Player.auto_jump = True

    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Empty source")
    if frame.shape[0] > frame.shape[1]:  # portrait video (phone) -> keep aspect ratio
        W, H = 540, 960
        d = player.dir
        player.reset()
        player.dir = d
    frame = cv2.resize(frame, (W, H))
    bg_img = cv2.resize(cv2.imread(args.bg), (W, H)) if args.bg else frame
    for d in detectors.values():
        d.set_background(bg_img)

    writer, logf = None, None
    if args.log:
        logf = open(args.log, "w", newline="")
        writer = csv.writer(logf)
        writer.writerow(["frame", "method", "alpha", "detect_ms", "total_ms",
                         "flicker", "solid_frac", "player_x", "player_y", "on_ground"])

    out_vw = None
    if args.out:
        out_vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))

    show_mask, frozen = True, False
    solid = np.zeros((H, W), np.uint8)
    prev_solid = solid.copy()
    last_t = time.perf_counter()
    fps_ema, idx = 0.0, 0

    while True:
        t0 = time.perf_counter()
        if idx > 0:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (W, H))

        # 1) platform extraction (+ temporal smoothing)
        td0 = time.perf_counter()
        if not frozen:
            solid = smoother(det.detect(frame))
        detect_ms = (time.perf_counter() - td0) * 1000

        # 2) game update (fixed dt for video files -> reproducible experiments)
        now = time.perf_counter()
        dt = 1 / 30 if isinstance(src, str) else min(now - last_t, 1 / 15)
        last_t = now
        if args.auto_run and player.on_ground and random.random() < 0.03:
            player.jump()
        player.update(solid, dt)
        coins.update(solid, player)

        # 3) metrics
        flicker = np.count_nonzero(solid != prev_solid) / solid.size
        prev_solid = solid.copy()
        total_ms = (time.perf_counter() - t0) * 1000
        fps_ema = 0.9 * fps_ema + 0.1 * (1000 / max(total_ms, 1e-3))
        if writer:
            writer.writerow([idx, det.name, args.alpha, f"{detect_ms:.2f}",
                             f"{total_ms:.2f}", f"{flicker:.5f}",
                             f"{np.count_nonzero(solid) / solid.size:.4f}",
                             f"{player.x:.1f}", f"{player.y:.1f}", int(player.on_ground)])

        # 4) render + input
        if out_vw is not None:
            out_vw.write(render(frame, solid, player, coins, show_mask,
                                [f"method: {det.name}  alpha: {args.alpha}",
                                 f"score: {coins.score}"]))
        if not args.headless:
            hud = [f"method: {det.name}  alpha: {args.alpha}  fps: {fps_ema:.0f}",
                   f"score: {coins.score}" + ("   [FROZEN]" if frozen else ""),
                   "b:bg a/d:run w:jump e:method m:mask f:freeze q:quit"]
            cv2.imshow("AR Platformer", render(frame, solid, player, coins, show_mask, hud))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("b"):
                for d in detectors.values():
                    d.set_background(frame)
                smoother.reset()
            elif key == ord("a"):
                player.dir = -1
            elif key == ord("d"):
                player.dir = 1
            elif key == ord("s"):
                player.dir = 0
            elif key in (ord("w"), ord(" ")):
                player.jump()
            elif key == ord("r"):
                player.reset()
            elif key == ord("e"):
                det = detectors["edge" if det.name == "bg" else "bg"]
                smoother.reset()
            elif key == ord("m"):
                show_mask = not show_mask
            elif key == ord("f"):
                frozen = not frozen

        idx += 1
        if args.max_frames and idx >= args.max_frames:
            break

    cap.release()
    if logf:
        logf.close()
    if out_vw is not None:
        out_vw.release()
    if not args.headless:
        cv2.destroyAllWindows()
    print(f"frames={idx} score={coins.score} final_player_y={player.y:.1f}")


if __name__ == "__main__":
    main()
