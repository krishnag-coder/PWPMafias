
"""Robot server with grayscale-only lane detection (no color detection).

How the lane detection works
  1. Bird's-eye view: the camera image is warped so the floor is seen from
     above. The warp is calibrated from ONE floor tile (CALIB_TILE below), so
     straight tape stays straight and every tile is a square.
  2. Tape mask (brightness only, no color): pixels much darker OR lighter than
     the floor around them. Thin grout lines and marble texture are removed
     with a width filter, and wide blobs (chair feet, shadows) are rejected.
  3. Center line from distances: for every floor point we compute the distance
     to the nearest tape. The center of a lane corridor is where you are
     equally far from both tapes (the "ridge" of that distance map). This works
     for lanes at any angle: straight, curved, S-curves, sideways and around
     corners, without assuming lanes run bottom-to-top.
     If only one tape is visible, the center is half a lane width away from it.
  4. Path tracking: starting at the robot, the center line is followed step by
     step (it can turn up to MAX_TURN_DEG per step). Gaps in the tape are
     bridged by continuing straight, and the result is smoothed over time.
  5. Every detected line is highlighted on the camera image, plus the
     center line; the two lanes beside the robot are reported in /lane_status.

Endpoints
  /video_feed_raw     camera stream
  /video_feed_lanes   camera stream: every detected line (green) and the
                      center line of the lane the robot is in (red)
  /video_feed_debug   bird's-eye view: tape mask, center candidates, path
  /lane_status        JSON: offset, heading_deg, lane width, fps
  /trim               GET/POST motor trim (fixes drifting left/right)
  /calibrate          click the 4 corners of a floor tile to calibrate the camera
  /action/<command>   POST: play, up, down, left, right, pause
"""

from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
import time
from PCA9685 import PCA9685

app = Flask(__name__)

# =============================================================================
# SETTINGS
# =============================================================================
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30
JPEG_QUALITY = 70

# Corners of ONE floor tile in the camera image, as fractions of the image
# width/height, order: top-left, top-right, bottom-right, bottom-left.
# (Measured from your photo. To re-calibrate: park the robot straight, take a
# screenshot of /video_feed_raw, and read off the 4 corners of a tile.)
CALIB_TILE = [(0.251, 0.319), (0.791, 0.319), (0.859, 0.707), (0.164, 0.707)]
# Easier: open http://<robot>:5001/calibrate and click the 4 corners of a tile.
# The result is saved to calib.json next to this file and loaded on start.
import json
import os
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")
try:
    with open(CALIB_FILE) as _f:
        CALIB_TILE = [tuple(p) for p in json.load(_f)["tile"]]
    print("Loaded camera calibration from", CALIB_FILE)
except (OSError, ValueError, KeyError):
    pass

LANE_WIDTH_TILES = 1.0      # distance between the two tapes, in tiles (learned live)
MIN_CONTRAST = 16           # how different (brightness) tape must be from the floor
MOTOR_TRIM = {"forward": 0, "backward": 0}   # see /trim and Robot below


# =============================================================================
# LANE DETECTION (grayscale only - no color detection)
# =============================================================================
def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


class LaneDetector:
    def __init__(self,
                 calib_tile=CALIB_TILE,
                 bev_size=(320, 384),        # bird's-eye image size (w, h)
                 tile_px=128,                # one tile in bird's-eye pixels
                 lane_width_tiles=LANE_WIDTH_TILES,
                 min_contrast=MIN_CONTRAST,
                 tape_width_tiles=0.06,      # typical tape width (1 inch on ~16 in tiles)
                 max_tape_width_tiles=0.20,  # wider blobs are not tape
                 step_tiles=0.08,            # path step length
                 max_turn_deg=32,            # max turn of the path per step
                 max_gap_steps=5,            # steps without evidence we bridge
                 max_path_tiles=2.8,
                 smoothing=0.45,             # 1 = no smoothing, lower = steadier
                 hold_frames=10,             # keep last path this long if lost
                 show_all_lines=True,      # highlight every detected line
                 k_low=3.0, k_high=4.0,    # thresholds, in floor-texture units
                 strong_frac=0.10):
        self.calib = np.float32(calib_tile)
        self.bw, self.bh = bev_size
        self.tile = float(tile_px)
        self.W = lane_width_tiles * tile_px
        self.W_min, self.W_max = 0.45 * tile_px, 2.0 * tile_px
        self.min_contrast = min_contrast
        self.k_low, self.k_high = k_low, k_high
        self.strong_frac = strong_frac
        self.max_half_tape = max_tape_width_tiles * tile_px / 2.0
        self.tape_px = tape_width_tiles * tile_px
        self.step = max(3.0, step_tiles * tile_px)
        self.cos_turn = np.cos(np.radians(max_turn_deg))
        self.max_turn = np.radians(max_turn_deg)
        self.max_gap = max_gap_steps
        self.max_steps = int(max_path_tiles * tile_px / self.step)
        self.alpha = smoothing
        self.hold_frames = hold_frames
        self.show_all_lines = show_all_lines

        self._size = None
        self.path = None            # smoothed center path (N x 2, bird's-eye px)
        self.missed = 0
        self.disagree = 0
        self.last_info = {}
        self.last_debug = None
        self.want_debug = False

    # ------------------------------------------------------------- geometry
    def _geometry(self, w, h):
        if self._size == (w, h):
            return
        self._size = (w, h)
        src = self.calib * np.float32([w, h])
        t = self.tile
        dst = np.float32([[0, 0], [t, 0], [t, t], [0, t]])
        M0 = cv2.getPerspectiveTransform(src, dst)
        # Shift so the bottom-center of the camera lands at bottom-center of
        # the bird's-eye image (that point is the robot).
        bc = cv2.perspectiveTransform(np.float32([[[w / 2.0, h - 1.0]]]), M0)[0, 0]
        T = np.array([[1, 0, self.bw / 2.0 - bc[0]],
                      [0, 1, self.bh - 2.0 - bc[1]],
                      [0, 0, 1]], dtype=np.float64)
        self.M = T @ M0
        self.Minv = np.linalg.inv(self.M)
        self.robot = np.array([self.bw / 2.0, self.bh - 2.0])

        # Part of the bird's-eye view the camera actually sees.
        ones = np.full((h, w), 255, np.uint8)
        valid = cv2.warpPerspective(ones, self.M, (self.bw, self.bh),
                                    flags=cv2.INTER_NEAREST, borderValue=0)
        self.valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
        self.valid_inner = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0

        h_ = _odd(self.tile * 0.165)                     # wider than tape, narrower than marble
        self.hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_, h_))
        t = max(3, int(round(self.tape_px * 0.65)) | 1)  # < tape width, > grout width
        self.thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
        self.valid_sample = self.valid.copy()
        self.valid_sample[:, ::2] = False             # half the pixels: faster stats
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area = 0.5 * self.tile
        self.path = None

    # ------------------------------------------------------------- tape mask
    def tape_mask(self, bev):
        # 1) Erase everything narrower than tape (grout lines, fine marble
        #    grain): closing removes thin dark lines, opening thin light ones.
        pre = cv2.morphologyEx(bev, cv2.MORPH_CLOSE, self.thin_kernel)
        pre = cv2.morphologyEx(pre, cv2.MORPH_OPEN, self.thin_kernel)
        g = cv2.GaussianBlur(pre, (3, 3), 0)
        # 2) Top-hat filters keep features narrower than the kernel that are
        #    darker (black-hat) or lighter (white-hat) than their surroundings:
        #    tape of any color, but not wide marble patches or lighting changes.
        dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.hat_kernel)
        light = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.hat_kernel)
        diff = cv2.max(dark, light).astype(np.float32)
        diff[~self.valid] = 0

        # Thresholds adapt to how textured the floor is right now.
        vals = diff[self.valid_sample]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1.0
        low = max(self.min_contrast, med + self.k_low * mad)
        high = max(low + 6, med + self.k_high * mad)

        # Hysteresis: weak pixels only count when connected to strong ones.
        weak = np.where(diff > low, 255, 0).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
        if n <= 1:
            return weak
        strong = (diff > high) & (weak > 0)
        n_strong = np.bincount(labels[strong], minlength=n)
        inside = cv2.distanceTransform(weak, cv2.DIST_L2, 3)
        thick = np.zeros(n, np.float32)
        ys, xs = np.nonzero(weak)
        np.maximum.at(thick, labels[ys, xs], inside[ys, xs])
        area = stats[:, cv2.CC_STAT_AREA]
        diag = np.hypot(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        keep = ((area >= self.min_area) &
                (n_strong >= self.strong_frac * area) &      # enough strong evidence
                (thick <= self.max_half_tape + 1.5) &        # not a fat blob
                (diag >= 0.35 * self.tile) &                 # line-like length
                (area <= diag * self.max_half_tape * 2.6))   # thin for its length
        keep[0] = False
        mask = np.where(keep[labels], 255, 0).astype(np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

    # ------------------------------------------------------------- center path
    def _window(self, cmap, c, r):
        x0, x1 = int(max(0, c[0] - r)), int(min(self.bw, c[0] + r + 1))
        y0, y1 = int(max(0, c[1] - r)), int(min(self.bh, c[1] + r + 1))
        if x0 >= x1 or y0 >= y1:
            return np.empty((0, 2))
        ys, xs = np.nonzero(cmap[y0:y1, x0:x1])
        return np.column_stack([xs + x0, ys + y0]).astype(np.float64)

    def _find_start(self, ridge, iso):
        guesses = []
        if self.path is not None:
            guesses.append(self.path[0])
        guesses.append(self.robot)
        for cmap in (ridge, iso):
            for gpt in guesses:
                pts = self._window(cmap, gpt, 0.75 * self.W)
                pts = pts[pts[:, 1] > self.bh * 0.35] if len(pts) else pts
                if len(pts):
                    d = np.hypot(*(pts - gpt).T)
                    return pts[np.argmin(d)]
        return None

    def _march_best(self, ridge, iso, start):
        """Try a few starting directions, keep the longest well-supported path."""
        heads = []
        if self.path is not None and len(self.path) > 2:
            h = self.path[min(2, len(self.path) - 1)] - self.path[0]
            if np.hypot(*h) > 1e-3:
                heads.append(h / np.hypot(*h))
        for deg in (0, -50, 50):
            a = np.radians(deg)
            heads.append(np.array([np.sin(a), -np.cos(a)]))
        best, best_score = None, 0
        for k, h in enumerate(heads):
            p = self._march(ridge, iso, start, h)
            if p is None:
                continue
            score = len(p) * (1.3 if k == 0 and len(heads) == 4 else 1.0)
            if score > best_score:
                best, best_score = p, score
        return best

    def _march(self, ridge, iso, start, h):

        pts, real = [start.copy()], [True]
        p, gap = start.copy(), 0
        R = self.step
        for _ in range(self.max_steps):
            target = p + R * h
            if not (0 <= target[0] < self.bw and 0 <= target[1] < self.bh) or \
                    not self.valid[int(target[1]), int(target[0])]:
                break
            found = None
            for cmap in (ridge, iso):
                c = self._window(cmap, target, 0.8 * R)
                if len(c) >= 2:
                    fwd = (c - p) @ h
                    c = c[fwd > 0.3 * R]
                    if len(c) >= 2:
                        found = c.mean(axis=0)
                        break
            if found is not None:
                d = found - p
                n = np.hypot(*d)
                if n > 1e-3:
                    d /= n
                    # limit how sharply the path may turn in one step
                    ang = np.arctan2(h[0] * d[1] - h[1] * d[0], h @ d)
                    ang = np.clip(ang, -self.max_turn, self.max_turn)
                    c_, s_ = np.cos(ang), np.sin(ang)
                    h = np.array([h[0] * c_ - h[1] * s_, h[0] * s_ + h[1] * c_])
                gap = 0
            else:
                gap += 1
                if gap > self.max_gap:
                    break
            p = p + R * h
            pts.append(p.copy())
            real.append(found is not None)
        # drop the extrapolated tail beyond the last real evidence
        last = max(i for i, r in enumerate(real) if r)
        pts = np.array(pts[:last + 1])
        return pts if len(pts) >= 3 else None

    def _resample(self, pts, spacing):
        seg = np.hypot(*np.diff(pts, axis=0).T)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < spacing:
            return pts
        t = np.arange(0, s[-1] + 1e-6, spacing)
        return np.column_stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])])

    def _smooth_in_time(self, new):
        """Blend with the previous path; ignore one-frame outliers."""
        sp = self.step
        new = self._resample(new, sp)
        if self.path is None:
            self.path = new
            return
        old = self.path
        n = min(len(old), len(new))
        dev = float(np.mean(np.hypot(*(old[:n] - new[:n]).T)))
        if dev > 0.3 * self.W:
            self.disagree += 1
            if self.disagree < 3:          # probably a glitch - keep old path
                return
            self.path, self.disagree = new, 0
            return
        self.disagree = 0
        a = self.alpha
        blended = (1 - a) * old[:n] + a * new[:n]
        target_len = int(round((1 - a) * len(old) + a * len(new)))
        if len(new) > n:
            tail = new[n:]
        else:
            tail = old[n:] + (blended[-1] - old[n - 1]) if len(old) > n else old[n:]
        path = np.vstack([blended, tail])[:max(3, target_len)]
        self.path = path

    # ------------------------------------------------------------- lanes
    def _lanes(self, mask, path):
        """Look left/right from each center point for the nearest tape."""
        tang = np.gradient(path, axis=0)
        tang /= np.maximum(np.hypot(*tang.T), 1e-6)[:, None]
        left_n = np.column_stack([tang[:, 1], -tang[:, 0]])
        dists = np.arange(2.0, 0.95 * self.W, 1.0)
        out = []
        for sign in (+1, -1):
            nrm = sign * left_n
            q = path[:, None, :] + dists[None, :, None] * nrm[:, None, :]
            xi = np.clip(q[..., 0].astype(int), 0, self.bw - 1)
            yi = np.clip(q[..., 1].astype(int), 0, self.bh - 1)
            hit = mask[yi, xi] > 0
            any_hit = hit.any(axis=1)
            d = np.where(any_hit, dists[np.argmax(hit, axis=1)] + 2.0, np.nan)
            if np.isfinite(d).sum() >= 3:
                med = np.nanmedian(d)
                d = np.where(np.abs(d - med) > 0.25 * self.W, np.nan, d)
            fill = np.nanmedian(d) if np.isfinite(d).any() else self.W / 2
            d = np.where(np.isfinite(d), d, fill)
            if len(d) >= 5:
                d = np.convolve(np.pad(d, 2, mode="edge"), np.ones(5) / 5, mode="valid")
            out.append((path + d[:, None] * nrm, int(any_hit.sum())))
        return out   # [(left_points, hits), (right_points, hits)]

    # ------------------------------------------------------------- main
    def process(self, frame):
        h, w = frame.shape[:2]
        self._geometry(w, h)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        fill = int(np.median(gray[::8, ::8]))
        bev = cv2.warpPerspective(gray, self.M, (self.bw, self.bh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        mask = self.tape_mask(bev)

        found_path = None
        ridge = iso = None
        if mask.any():
            dist = cv2.distanceTransform(cv2.bitwise_not(mask), cv2.DIST_L2, 3)
            ridge = ((dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 0.5) &
                     (dist > 0.25 * self.W) & (dist < 0.75 * self.W) & self.valid_inner)
            iso = (np.abs(dist - self.W / 2.0) < 1.0) & self.valid_inner
            start = self._find_start(ridge, iso)
            if start is not None:
                found_path = self._march_best(ridge, iso, start)
            if found_path is not None:
                # learn the real lane width from ridge points on the path
                xi = np.clip(found_path[:, 0].astype(int), 0, self.bw - 1)
                yi = np.clip(found_path[:, 1].astype(int), 0, self.bh - 1)
                on = ridge[yi, xi] | ridge[np.clip(yi + 1, 0, self.bh - 1), xi]
                if on.sum() >= 3:
                    wm = 2.0 * float(np.median(dist[yi[on], xi[on]]))
                    self.W = float(np.clip(0.9 * self.W + 0.1 * wm, self.W_min, self.W_max))

        if found_path is not None:
            self._smooth_in_time(found_path)
            self.missed = 0
        else:
            self.missed += 1
            if self.missed > self.hold_frames:
                self.path = None

        info = {"center_found": self.path is not None, "tracking": found_path is not None,
                "offset": None, "heading_deg": None, "left_lane": False, "right_lane": False,
                "lane_width_tiles": round(self.W / self.tile, 2)}
        lanes = None
        if self.path is not None and len(self.path) >= 3:
            lanes = self._lanes(mask, self.path)
            info["left_lane"] = lanes[0][1] >= 3
            info["right_lane"] = lanes[1][1] >= 3
            # Steering numbers in the robot's frame (robot at bottom-center, facing up).
            look = min(len(self.path) - 1, int(0.5 * self.tile / self.step))
            info["offset"] = round(float((self.path[look, 0] - self.robot[0]) / (self.W / 2)), 3)
            d = self.path[min(3, len(self.path) - 1)] - self.path[0]
            info["heading_deg"] = round(float(np.degrees(np.arctan2(d[0], -d[1]))), 1)
        self.last_info = info

        out = self._draw(frame, mask, lanes, info)
        if self.want_debug:
            self._draw_debug(bev, mask, ridge, iso, lanes)
        return out, info

    # ------------------------------------------------------------- drawing
    def _to_cam(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Minv).reshape(-1, 2).round().astype(np.int32)

    def _draw(self, frame, mask, lanes, info):
        out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w = out.shape[:2]
        thick = max(2, w // 160)
        if self.show_all_lines and mask.any():
            # Every detected line, drawn exactly where it is on the floor.
            cam_mask = cv2.warpPerspective(mask, self.Minv, (w, h), flags=cv2.INTER_NEAREST)
            sel = cam_mask > 0
            out[sel] = (0.35 * out[sel] + 0.65 * np.array([0, 255, 0])).astype(np.uint8)
        if lanes is not None:
            cv2.polylines(out, [self._to_cam(self.path)], False, (0, 0, 255), thick + 1, cv2.LINE_AA)

        txt = "lanes L:%s R:%s" % ("Y" if info["left_lane"] else "-",
                                   "Y" if info["right_lane"] else "-")
        if info["offset"] is not None:
            txt += "  offset %+.2f  heading %+.0f deg" % (info["offset"], info["heading_deg"])
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
        cv2.putText(out, txt, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return out

    def _draw_debug(self, bev, mask, ridge, iso, lanes):
        dbg = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR) // 2
        dbg[~self.valid] = (40, 0, 40)
        dbg[mask > 0] = (255, 255, 255)
        if iso is not None:
            dbg[iso] = (120, 120, 0)
        if ridge is not None:
            dbg[ridge] = (255, 150, 0)
        if lanes is not None:
            for pts, _ in lanes:
                cv2.polylines(dbg, [pts.astype(np.int32)], False, (0, 255, 0), 2)
            cv2.polylines(dbg, [self.path.astype(np.int32)], False, (0, 0, 255), 2)
        cv2.circle(dbg, tuple(self.robot.astype(int)), 5, (0, 0, 255), -1)
        self.last_debug = dbg

    def reset(self):
        self.path = None
        self.missed = 0

    def set_calibration(self, tile_pts):
        self.calib = np.float32(tile_pts)
        self._size = None            # rebuild the bird's-eye geometry next frame


lane_detector = LaneDetector()

# --- CAMERA + DETECTION PIPELINE ---
class FrameChannel:
    """Holds the newest JPEG of one stream; viewers wait for the next one."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.last_request = 0.0

    def publish(self, jpeg):
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            self.cond.notify_all()

    def wanted(self):
        # Only spend CPU encoding a stream if someone watched it recently.
        return time.time() - self.last_request < 2.0

    def stream(self):
        last = -1
        while True:
            with self.cond:
                self.last_request = time.time()
                self.cond.wait_for(lambda: self.jpeg is not None and self.seq != last,
                                   timeout=1.0)
                if self.seq == last or self.jpeg is None:
                    continue
                last, jpeg = self.seq, self.jpeg
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')


def _encode(img):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else None


class VideoCamera:
    """Two background threads:

    * capture thread - reads the camera as fast as it delivers and keeps only
      the newest frame (old frames are dropped, so there is no growing lag).
    * detect thread  - always works on the newest frame, never on a backlog,
      and publishes the result. Video streams just send what is ready, so a
      slow browser never slows the detector and vice versa.
    """

    def __init__(self, detector, index=0):
        self.detector = detector
        self.video = cv2.VideoCapture(index)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.video.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # don't queue stale frames

        self.raw = FrameChannel()
        self.lanes = FrameChannel()
        self.debug = FrameChannel()
        self.info_lock = threading.Lock()
        self.info = {}
        self.fps = 0.0

        self._frame = None
        self._frame_id = 0
        self._new_frame = threading.Condition()
        self.running = True
        for target in (self._capture_loop, self._detect_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()

    def stop(self):
        self.running = False
        if self.video.isOpened():
            self.video.release()

    def _capture_loop(self):
        while self.running:
            ok, frame = self.video.read() if self.video.isOpened() else (False, None)
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            with self._new_frame:
                self._frame = frame
                self._frame_id += 1
                self._new_frame.notify_all()
            if self.raw.wanted():
                self.raw.publish(_encode(frame))

    def _detect_loop(self):
        last_id = -1
        t_prev = time.time()
        while self.running:
            with self._new_frame:
                self._new_frame.wait_for(
                    lambda: self._frame is not None and self._frame_id != last_id, timeout=1.0)
                if self._frame is None or self._frame_id == last_id:
                    continue
                frame, last_id = self._frame, self._frame_id

            self.detector.want_debug = self.debug.wanted()
            try:
                annotated, info = self.detector.process(frame)
            except Exception as exc:          # never let one bad frame kill the thread
                print("lane detection error:", exc)
                self.detector.reset()
                continue

            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(1e-3, now - t_prev))
            t_prev = now
            info = dict(info, fps=round(self.fps, 1))
            with self.info_lock:
                self.info = info

            if self.lanes.wanted():
                self.lanes.publish(_encode(annotated))
            if self.detector.want_debug and self.detector.last_debug is not None:
                self.debug.publish(_encode(self.detector.last_debug))

    def latest_frame(self):
        with self._new_frame:
            return None if self._frame is None else self._frame.copy()

    def lane_info(self):
        with self.info_lock:
            return dict(self.info)


pi_camera = VideoCamera(lane_detector)

STREAM = 'multipart/x-mixed-replace; boundary=frame'


@app.route('/video_feed_lanes')
def video_feed_lanes():
    return Response(pi_camera.lanes.stream(), mimetype=STREAM)


@app.route('/video_feed_raw')
def video_feed_raw():
    return Response(pi_camera.raw.stream(), mimetype=STREAM)


@app.route('/video_feed_debug')
def video_feed_debug():
    """Bird's-eye view of the line mask, search windows and fitted lanes."""
    return Response(pi_camera.debug.stream(), mimetype=STREAM)


@app.route('/lane_status')
def lane_status():
    """Latest detection result.

    offset: lane center relative to the robot, about -1 (far left) .. +1 (far right)
    heading_deg: direction of the center line; + = bending right
    fps: how many frames per second the detector is processing
    """
    return jsonify(pi_camera.lane_info())


CALIBRATE_PAGE = """<!doctype html><html><head><title>Calibrate camera</title>
<style>body{font-family:sans-serif;margin:16px}#w{position:relative;display:inline-block}
img{max-width:95vw;cursor:crosshair;display:block}.d{position:absolute;width:12px;height:12px;
margin:-6px;border-radius:6px;background:#f0f;border:2px solid #fff}</style></head><body>
<h3>Camera calibration</h3>
<p>Park the robot on the floor. Click the 4 corners of ONE floor tile, in this order:
<b>top-left, top-right, bottom-right, bottom-left</b> (a tile near the middle-bottom of the view).</p>
<div id="w"><img id="i" src="/snapshot"></div>
<p id="s">Clicks: 0 / 4</p><button onclick="location.reload()">Start over</button>
<script>
var pts=[],img=document.getElementById('i'),w=document.getElementById('w');
img.onclick=function(e){if(pts.length>=4)return;var r=img.getBoundingClientRect();
var x=(e.clientX-r.left)/r.width,y=(e.clientY-r.top)/r.height;pts.push([x,y]);
var d=document.createElement('div');d.className='d';d.style.left=(x*100)+'%';d.style.top=(y*100)+'%';w.appendChild(d);
document.getElementById('s').textContent='Clicks: '+pts.length+' / 4';
if(pts.length==4){fetch('/calibrate',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({tile:pts})}).then(r=>r.json()).then(j=>{document.getElementById('s').textContent=
'Saved: '+JSON.stringify(j.tile)+' - check /video_feed_debug: straight tape should look straight.';});}};
</script></body></html>"""


@app.route("/snapshot")
def snapshot():
    frame = pi_camera.latest_frame()
    if frame is None:
        return "no camera frame yet", 503
    return Response(_encode(frame), mimetype="image/jpeg")


@app.route("/calibrate", methods=["GET", "POST"])
def calibrate():
    if request.method == "GET":
        return CALIBRATE_PAGE
    data = request.get_json(silent=True) or {}
    pts = data.get("tile")
    if not (isinstance(pts, list) and len(pts) == 4 and
            all(isinstance(p, list) and len(p) == 2 for p in pts)):
        return jsonify({"error": "send {'tile': [[x,y] x4]} as fractions"}), 400
    pts = [(round(float(x), 4), round(float(y), 4)) for x, y in pts]
    lane_detector.set_calibration(pts)
    try:
        with open(CALIB_FILE, "w") as f:
            json.dump({"tile": pts}, f)
    except OSError as exc:
        print("could not save calibration:", exc)
    return jsonify({"tile": pts})


# =============================================================================
# ROBOT CONTROL
# =============================================================================
class Robot:
    """Motor A = PWMA/AIN1/AIN2, motor B = PWMB/BIN1/BIN2.

    Drift fix: the original code always added +5 to motor A when driving
    forward and +7 to motor B when reversing, which pulls the robot to one
    side forward and to the other side in reverse. That is now a trim you can
    tune live with /trim (no restart):
        trim > 0  -> motor A faster, motor B slower
        trim < 0  -> motor B faster, motor A slower
    Drive straight for ~2 m; if it drifts, change the trim by 1-2 and repeat.
    """

    def __init__(self):
        self.PWMA = 0
        self.AIN1 = 2
        self.AIN2 = 1
        self.PWMB = 5
        self.BIN1 = 3
        self.BIN2 = 4

        self.pwm = PCA9685(0x40, debug=False)
        self.pwm.setPWMFreq(50)
        self.powered_on = False
        self.trim = dict(MOTOR_TRIM)
        self.motion = None          # (command, speed) currently being driven

    @staticmethod
    def _clamp(v):
        return int(max(0, min(100, round(v))))

    def _drive(self, speed_a, speed_b, a_forward, b_forward):
        self.pwm.setDutycycle(self.PWMA, self._clamp(speed_a))
        self.pwm.setLevel(self.AIN1, 0 if a_forward else 1)
        self.pwm.setLevel(self.AIN2, 1 if a_forward else 0)
        self.pwm.setDutycycle(self.PWMB, self._clamp(speed_b))
        self.pwm.setLevel(self.BIN1, 0 if b_forward else 1)
        self.pwm.setLevel(self.BIN2, 1 if b_forward else 0)

    def stop_motors(self):
        self.motion = None
        self.pwm.setDutycycle(self.PWMA, 0)
        self.pwm.setLevel(self.AIN1, 0)
        self.pwm.setLevel(self.AIN2, 0)
        self.pwm.setDutycycle(self.PWMB, 0)
        self.pwm.setLevel(self.BIN1, 0)
        self.pwm.setLevel(self.BIN2, 0)

    def toggle_power(self):
        self.powered_on = not self.powered_on
        if not self.powered_on:
            self.stop_motors()
        print(f"-> Robot Power System: {'ON' if self.powered_on else 'OFF'}")
        return self.powered_on

    def move_forward(self, speed=45):
        t = self.trim["forward"] / 2.0
        print(f"Moving Forward at speed {speed} (trim {self.trim['forward']:+})")
        self._drive(speed + t, speed - t, True, True)
        self.motion = ("up", speed)

    def move_backward(self, speed=45):
        t = self.trim["backward"] / 2.0
        print(f"Moving Backward at speed {speed} (trim {self.trim['backward']:+})")
        self._drive(speed + t, speed - t, False, False)
        self.motion = ("down", speed)

    def turn(self, direction, speed=45):
        if direction == "right":
            print(f"Turning Right at speed {speed}")
            self._drive(speed, speed, True, False)
        elif direction == "left":
            print(f"Turning Left at speed {speed}")
            self._drive(speed, speed, False, True)
        else:
            raise ValueError("Direction must be 'left' or 'right'")
        self.motion = (direction, speed)

    def set_trim(self, forward=None, backward=None):
        if forward is not None:
            self.trim["forward"] = float(max(-30, min(30, forward)))
        if backward is not None:
            self.trim["backward"] = float(max(-30, min(30, backward)))
        # apply immediately if we are driving straight right now
        if self.motion and self.motion[0] == "up":
            self.move_forward(self.motion[1])
        elif self.motion and self.motion[0] == "down":
            self.move_backward(self.motion[1])
        return dict(self.trim)

    def execute(self, command, payload=None):
        payload = payload or {}

        if command == "play":
            return {
                "status": "executed",
                "robot_powered_on": self.toggle_power()
            }

        if not self.powered_on and command in ["up", "down", "left", "right"]:
            return {
                "status": "ignored",
                "reason": "Robot system is off. Use 'play' to turn on."
            }, 400

        speed = payload.get("speed", 50)

        if command == "up":
            self.move_forward(speed)
        elif command == "down":
            self.move_backward(speed)
        elif command == "left":
            self.turn("left", speed)
        elif command == "right":
            self.turn("right", speed)
        elif command == "pause":
            print("Executing Emergency Stop")
            self.stop_motors()
        else:
            return {
                "status": "error",
                "reason": "Unknown command"
            }, 400

        return {
            "status": "executed",
            "command": command,
            "robot_powered_on": self.powered_on
        }


robot = Robot()


@app.route("/action/<command>", methods=["POST"])
def handle_action(command):
    payload = request.get_json(silent=True) or {}
    result = robot.execute(command, payload)
    if isinstance(result, tuple):
        response, status_code = result
        return jsonify(response), status_code
    return jsonify(result)


@app.route("/trim", methods=["GET", "POST"])
def trim():
    """GET -> current trim.  POST {"forward": -4, "backward": 3} -> set it.

    Also works from a browser address bar: /trim?forward=-4&backward=3
    """
    data = request.get_json(silent=True) or {}
    fwd = data.get("forward", request.args.get("forward"))
    bwd = data.get("backward", request.args.get("backward"))
    if fwd is not None or bwd is not None:
        robot.set_trim(None if fwd is None else float(fwd),
                       None if bwd is None else float(bwd))
    return jsonify(robot.trim)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)
