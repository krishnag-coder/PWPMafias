
"""Robot server + grayscale-only lane detector (no color detection).

Finds two lane boundaries (straight, curved, S-curved, dashed/broken) and
generates a continuous center line.

Pipeline
  1. Grayscale + CLAHE  -> evens out lighting / shadows.
  2. Local-contrast mask -> |pixel - local background|. Catches tape/lines that
     are darker OR lighter than the floor, without looking at hue at all.
     A morphological "open" removes thin features (grout lines, cracks) and
     a blob-size filter removes specks.
  3. Bird's-eye warp     -> lanes become ~parallel, curves are easy to fit.
  4. Find lanes          -> search around last frame's curves when we have
     them; otherwise histogram peaks + sliding windows. Windows keep going
     through gaps by following the lane's current direction, so dashed or
     broken lines stay connected.
  5. Fit x = f(y)        -> picks degree 1/2/3 automatically (straight / curve /
     S-curve) using the lowest degree that fits well.
  6. Sanity + memory     -> rejects crossed / too-narrow / too-wide pairs,
     smooths the fits over time, and keeps a lane alive for a few frames if it
     vanishes.
  7. Center line         -> average of both lanes where both are seen; where
     only one lane is seen, offset it sideways (along its normal, so curves
     stay correct) by half the learned lane width.

Endpoints
  /video_feed_raw     camera stream
  /video_feed_lanes   camera stream with lanes (green) and center line (red)
  /video_feed_debug   bird's-eye line mask, search windows and fitted lanes
  /lane_status        JSON: offset, heading_deg, which lanes are tracked
  /action/<command>   POST: play, up, down, left, right, pause
"""

from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
import time
from PCA9685 import PCA9685

app = Flask(__name__)


# --- LANE DETECTION (grayscale only, no color) ---
def _odd(n):
    n = int(n)
    return n if n % 2 == 1 else n + 1


class _Track:
    """Smoothed memory of one lane boundary (in bird's-eye coordinates)."""

    def __init__(self):
        self.coeffs = None      # cubic coefficients (highest power first)
        self.y_top = None       # highest (smallest y) point we trust
        self.y_bot = None       # lowest point we trust (lane may exit the frame)
        self.missed = 0

    @property
    def active(self):
        return self.coeffs is not None

    def x(self, y):
        return np.polyval(self.coeffs, y)


class LaneDetector:
    def __init__(self,
                 # Perspective trapezoid in camera image, as fractions of (w, h):
                 # top-left, top-right, bottom-left, bottom-right.
                 src=((0.18, 0.63), (0.82, 0.63), (0.0, 1.0), (1.0, 1.0)),
                 dst_x=(0.20, 0.80),
                 min_contrast=18,          # min |pixel - background| to count as a line
                 min_line_width=5,         # px; thinner features (grout, cracks) are removed
                 min_blob_area_frac=0.0004,
                 n_windows=12,
                 margin_frac=0.12,         # half-width of search window / image width
                 minpix=20,                # pixels needed to trust a window
                 max_gap_windows=4,        # empty windows to bridge (dashes / breaks)
                 min_fit_pixels=120,
                 smoothing=0.45,           # 0 = frozen, 1 = no smoothing
                 max_missed_frames=8,      # keep a lost lane alive this long
                 expected_lane_width_frac=0.60,
                 lookahead_frac=0.60):     # row (in bird's-eye) used for steering
        self.src_frac = np.float32(src)
        self.dst_x = dst_x
        self.min_contrast = min_contrast
        self.min_line_width = min_line_width
        self.min_blob_area_frac = min_blob_area_frac
        self.n_windows = n_windows
        self.margin_frac = margin_frac
        self.minpix = minpix
        self.max_gap_windows = max_gap_windows
        self.min_fit_pixels = min_fit_pixels
        self.alpha = smoothing
        self.max_missed = max_missed_frames
        self.expected_lane_width_frac = expected_lane_width_frac
        self.lookahead_frac = lookahead_frac

        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._size = None
        self.left = _Track()
        self.right = _Track()
        self.lane_width = None
        self.last_info = {}
        self.last_debug = None

    # ------------------------------------------------------------------ setup
    def reset(self):
        self.left, self.right = _Track(), _Track()
        self.lane_width = None

    def _ensure_geometry(self, w, h):
        if self._size == (w, h):
            return
        self._size = (w, h)
        src = self.src_frac * np.float32([w - 1, h - 1])
        x0, x1 = self.dst_x
        dst = np.float32([[w * x0, 0], [w * x1, 0], [w * x0, h - 1], [w * x1, h - 1]])
        self.M = cv2.getPerspectiveTransform(src, dst)
        self.Minv = cv2.getPerspectiveTransform(dst, src)
        self.reset()
        self.lane_width = w * self.expected_lane_width_frac

    # ------------------------------------------------------- 1-2. binary mask
    def make_binary(self, frame):
        """Line mask from brightness contrast only (no hue / color thresholds)."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        gray = self._clahe.apply(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Local background = big box blur. Lines stand out from it whether they
        # are darker or lighter than the floor.
        k = _odd(max(31, w // 8))
        background = cv2.blur(gray, (k, k))
        diff = cv2.absdiff(gray, background)

        otsu, _ = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(self.min_contrast, otsu)
        _, mask = cv2.threshold(diff, thr, 255, cv2.THRESH_BINARY)

        # Fill small holes inside the tape, then drop features thinner than a line.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        if self.min_line_width > 1:
            kern = np.ones((self.min_line_width, self.min_line_width), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kern)

        # Drop small specks.
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        min_area = self.min_blob_area_frac * w * h
        keep = np.zeros(n, dtype=bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
        return np.where(keep[labels], 255, 0).astype(np.uint8)

    # ------------------------------------------------------- 4. find pixels
    def _find_bases(self, warped):
        h, w = warped.shape
        hist = np.count_nonzero(warped[h // 2:, :], axis=0).astype(float)
        k = max(5, w // 40)
        hist = np.convolve(hist, np.ones(k) / k, mode="same")
        if hist.max() < 3:
            return None, None

        floor = max(3.0, 0.2 * hist.max())
        p1 = int(np.argmax(hist))
        second = hist.copy()
        excl = int(w * 0.22)
        second[max(0, p1 - excl):min(w, p1 + excl)] = 0
        if second.max() >= floor:
            p2 = int(np.argmax(second))
            return min(p1, p2), max(p1, p2)
        return (p1, None) if p1 < w / 2 else (None, p1)

    def _sliding_window(self, base_x, nzx, nzy, w, h, windows=None):
        if base_x is None:
            return np.array([], dtype=int)
        wh = h // self.n_windows
        margin = int(w * self.margin_frac)
        cur, dx, empty = float(base_x), 0.0, 0
        found, have_hit = [], False

        for win in range(self.n_windows):
            y_lo, y_hi = h - (win + 1) * wh, h - win * wh
            good = ((nzy >= y_lo) & (nzy < y_hi) &
                    (nzx >= cur - margin) & (nzx < cur + margin)).nonzero()[0]
            if windows is not None:
                windows.append((int(cur - margin), y_lo, int(cur + margin), y_hi))

            if len(good) >= self.minpix:
                new = float(np.median(nzx[good]))
                if have_hit:
                    dx = 0.5 * dx + 0.5 * (new - cur)   # lane direction (momentum)
                cur, empty, have_hit = new, 0, True
                found.append(good)
            else:
                # Gap: keep following the lane's direction so we re-acquire it.
                empty += 1
                if empty > self.max_gap_windows:
                    break
                cur += dx
            if cur < -margin or cur > w + margin:
                break   # lane left the image (sharp turn)
        return np.concatenate(found) if found else np.array([], dtype=int)

    def _around_prior(self, track, nzx, nzy, w, h):
        margin = w * self.margin_frac
        y_min = max(0, track.y_top - 2 * h // self.n_windows)
        sel = nzy >= y_min
        px = track.x(nzy)
        return (sel & (np.abs(nzx - px) < margin)).nonzero()[0]

    # ------------------------------------------------------- 5. polynomial fit
    def _fit(self, xs, ys, h):
        if len(xs) < self.min_fit_pixels:
            return None
        span = ys.max() - ys.min()
        if span < h * 0.12:
            return None
        max_deg = 1 if span < h * 0.25 else (2 if span < h * 0.55 else 3)

        fits = []
        for d in range(1, max_deg + 1):
            c = np.polyfit(ys, xs, d)
            rms = float(np.sqrt(np.mean((np.polyval(c, ys) - xs) ** 2)))
            fits.append((c, rms))
        best = min(r for _, r in fits)
        for c, r in fits:                       # lowest degree that is good enough
            if r <= best + 1.5:
                coeffs = np.concatenate([np.zeros(4 - len(c)), c])
                return {"coeffs": coeffs, "y_top": float(ys.min()),
                        "y_bot": float(ys.max()), "n": len(xs)}

    # ------------------------------------------------------- 6. checks + memory
    @staticmethod
    def _perp_widths(lc, rc, ys):
        """Lane width measured perpendicular to the lanes (correct on curves)."""
        dx = np.polyval(rc, ys) - np.polyval(lc, ys)
        slope = (np.polyval(np.polyder(lc), ys) + np.polyval(np.polyder(rc), ys)) / 2
        return dx / np.sqrt(1 + slope ** 2)

    def _overlap(self, a, b):
        y0, y1 = max(a["y_top"], b["y_top"]), min(a["y_bot"], b["y_bot"])
        return (y0, y1) if y1 - y0 > 10 else None

    def _pair_ok(self, L, R, h):
        ov = self._overlap(L, R)
        if ov is None:
            # Never seen at the same height: just require right to be right of left.
            y = (L["y_bot"] + R["y_bot"]) / 2
            return np.polyval(R["coeffs"], y) - np.polyval(L["coeffs"], y) > 0.45 * self.lane_width
        ys = np.linspace(ov[0], ov[1], 20)
        widths = self._perp_widths(L["coeffs"], R["coeffs"], ys)
        exp = self.lane_width
        return (widths.min() > 0.45 * exp and widths.max() < 1.6 * exp and
                widths.max() - widths.min() < 0.5 * exp)

    def _consistent(self, det, track, w, h):
        if det is None or not track.active:
            return det is not None
        y0, y1 = max(det["y_top"], track.y_top), min(det["y_bot"], track.y_bot)
        if y1 - y0 < 10:
            y0, y1 = det["y_top"], det["y_bot"]
        ys = np.linspace(y0, y1, 15)
        dev = np.abs(np.polyval(det["coeffs"], ys) - track.x(ys))
        return float(np.mean(dev)) < 0.2 * w

    def _update(self, track, det):
        if det is None:
            track.missed += 1
            if track.missed > self.max_missed:
                track.coeffs = None
            return
        a = self.alpha
        if track.active:
            track.coeffs = (1 - a) * track.coeffs + a * det["coeffs"]
            track.y_top = (1 - a) * track.y_top + a * det["y_top"]
            track.y_bot = (1 - a) * track.y_bot + a * det["y_bot"]
        else:
            track.coeffs = det["coeffs"].copy()
            track.y_top, track.y_bot = det["y_top"], det["y_bot"]
        track.missed = 0

    # ------------------------------------------------------- 7. center line
    @staticmethod
    def _offset_curve(track, ys, dist):
        """Shift a curve sideways along its normal (positive = to the right)."""
        xs = track.x(ys)
        slope = np.polyval(np.polyder(track.coeffs), ys)       # dx/dy
        norm = np.sqrt(1 + slope ** 2)
        cx = xs + dist / norm
        cy = ys - dist * slope / norm
        order = np.argsort(cy)
        valid = (ys >= cy.min()) & (ys <= cy.max())
        return np.interp(ys, cy[order], cx[order]), valid

    def _center(self, h):
        tracks = [t for t in (self.left, self.right) if t.active]
        if not tracks:
            return None, None
        y_top = int(max(0, min(t.y_top for t in tracks)))
        ys = np.arange(y_top, h, dtype=float)
        half = self.lane_width / 2.0

        # Each visible lane proposes a center (itself shifted half a lane width
        # along its normal). Proposals are blended with weights that fade out
        # near the ends of where each lane was actually seen, so there is no
        # jump when one lane leaves the frame or has a break.
        fade = max(20.0, h * 0.08)
        num = np.zeros_like(ys)
        den = np.zeros_like(ys)
        cov = []
        for track, sign in ((self.left, +1), (self.right, -1)):
            if not track.active:
                continue
            prop, valid = self._offset_curve(track, ys, sign * half)
            bot = h + fade if track.y_bot > h * 0.75 else track.y_bot
            wgt = (np.clip((ys - track.y_top) / fade + 1, 0, 1) *
                   np.clip((bot - ys) / fade + 1, 0, 1) * valid)
            wgt = wgt * (1.0 / (1 + track.missed))   # trust fresh lanes more
            num += wgt * np.nan_to_num(prop)
            den += wgt
            cov.append(wgt)
        cx = np.where(den > 1e-6, num / np.maximum(den, 1e-6), np.nan)
        if len(cov) == 2:
            # Where both lanes are seen, the plain midpoint is the most robust
            # center (no dependence on the learned width or on curvature).
            wb = np.minimum(cov[0], cov[1])
            mid = (self.left.x(ys) + self.right.x(ys)) / 2.0
            cx = np.where(np.isnan(cx), mid, (1 - wb) * cx + wb * mid)
            cx = np.where(den > 1e-6, cx, np.nan)
        ok = ~np.isnan(cx)
        if ok.sum() < 5:
            return None, None
        # Fill any interior gap and keep one continuous line.
        idx = np.arange(len(ys))
        lo, hi = idx[ok][0], idx[ok][-1]
        ys, cx = ys[lo:hi + 1], np.interp(ys[lo:hi + 1], ys[ok], cx[ok])
        # If the lanes reach the bottom but the center stops a few px short,
        # extend it straight down so it always starts at the robot.
        if h - 1 - ys[-1] < h * 0.1 and len(ys) > 10:
            ext = np.arange(ys[-1] + 1, h, dtype=float)
            slope = (cx[-1] - cx[-10]) / (ys[-1] - ys[-10])
            ys = np.concatenate([ys, ext])
            cx = np.concatenate([cx, cx[-1] + slope * (ext - ys[-len(ext) - 1])])
        # Light smoothing so switching between sources does not leave a step.
        if len(cx) > 15:
            k = 15
            pad = np.pad(cx, k // 2, mode="edge")
            cx = np.convolve(pad, np.ones(k) / k, mode="valid")
        return cx, ys

    # ------------------------------------------------------- main entry point
    def process(self, frame, draw=True):
        """Return (annotated_frame, info_dict)."""
        h, w = frame.shape[:2]
        self._ensure_geometry(w, h)

        binary = self.make_binary(frame)
        warped = cv2.warpPerspective(binary, self.M, (w, h), flags=cv2.INTER_NEAREST)
        nzy, nzx = warped.nonzero()

        # Find candidate pixels for each side.
        windows = []
        bases = None
        dets = {}
        for name, track in (("left", self.left), ("right", self.right)):
            inds = np.array([], dtype=int)
            if track.active:
                inds = self._around_prior(track, nzx, nzy, w, h)
            if len(inds) < self.min_fit_pixels:
                if bases is None:
                    bases = self._find_bases(warped)
                    if self.left.active and self.right.active:
                        bases = (int(self.left.x(h - 1)), int(self.right.x(h - 1)))
                    elif self.left.active and bases[1] is None and bases[0] is not None:
                        # one peak only - decide which side it belongs to
                        lx = self.left.x(h - 1)
                        if abs(bases[0] - lx) > 0.5 * self.lane_width:
                            bases = (None, bases[0])
                base = bases[0] if name == "left" else bases[1]
                inds = self._sliding_window(base, nzx, nzy, w, h, windows)
            dets[name] = self._fit(nzx[inds], nzy[inds], h) if len(inds) else None

        L, R = dets["left"], dets["right"]
        if not self._consistent(L, self.left, w, h):
            L = None
        if not self._consistent(R, self.right, w, h):
            R = None

        if L is not None and R is not None and not self._pair_ok(L, R, h):
            # Keep the better-supported side, drop the other.
            if L["n"] >= R["n"]:
                R = None
            else:
                L = None

        if L is not None and R is not None and self._overlap(L, R):
            ov = self._overlap(L, R)
            ys = np.linspace(ov[0], ov[1], 20)
            width = float(np.median(self._perp_widths(L["coeffs"], R["coeffs"], ys)))
            self.lane_width = 0.85 * self.lane_width + 0.15 * width

        self._update(self.left, L)
        self._update(self.right, R)

        # If the two remembered tracks ever cross, drop the stale one.
        if self.left.active and self.right.active:
            if self.right.x(h - 1) - self.left.x(h - 1) < 0.3 * self.lane_width:
                stale = self.left if self.left.missed >= self.right.missed else self.right
                stale.coeffs = None

        center_x, center_y = self._center(h)

        # Steering numbers (bird's-eye space).
        info = {
            "left_detected": L is not None, "right_detected": R is not None,
            "left_tracked": self.left.active, "right_tracked": self.right.active,
            "center_found": center_x is not None,
            "offset": None, "heading_deg": None,
            "lane_width_px": round(float(self.lane_width), 1),
        }
        if center_x is not None:
            y_look = h * self.lookahead_frac
            cx_look = float(np.interp(y_look, center_y, center_x))
            # + means the lane center is to the right of the robot -> steer right
            info["offset"] = round((cx_look - w / 2.0) / (self.lane_width / 2.0), 3)
            dy = (h - 1) - max(center_y[0], y_look)
            if dy > 1:
                dx = center_x[-1] - np.interp(h - 1 - dy, center_y, center_x)
                info["heading_deg"] = round(float(np.degrees(np.arctan2(-dx, dy))), 1)
        self.last_info = info

        if not draw:
            return frame, info
        out = self._draw(frame, warped, center_x, center_y, windows, info)
        return out, info

    # ------------------------------------------------------- drawing
    def _draw(self, frame, warped, center_x, center_y, windows, info):
        h, w = frame.shape[:2]
        overlay = np.zeros_like(frame) if frame.ndim == 3 else np.zeros((h, w, 3), np.uint8)
        lane_pts = {}
        for name, track in (("left", self.left), ("right", self.right)):
            if not track.active:
                continue
            bot = h if track.y_bot > h * 0.75 else int(track.y_bot)
            ys = np.arange(int(max(0, track.y_top)), bot, dtype=float)
            pts = np.column_stack([track.x(ys), ys]).astype(np.int32)
            lane_pts[name] = pts

        if "left" in lane_pts and "right" in lane_pts:
            y0 = max(lane_pts["left"][0, 1], lane_pts["right"][0, 1])
            y1 = min(lane_pts["left"][-1, 1], lane_pts["right"][-1, 1])
            lp = lane_pts["left"][(lane_pts["left"][:, 1] >= y0) & (lane_pts["left"][:, 1] <= y1)]
            rp = lane_pts["right"][(lane_pts["right"][:, 1] >= y0) & (lane_pts["right"][:, 1] <= y1)]
            if len(lp) > 1 and len(rp) > 1:
                cv2.fillPoly(overlay, [np.vstack([lp, rp[::-1]])], (0, 70, 0))
        for pts in lane_pts.values():
            cv2.polylines(overlay, [pts], False, (0, 255, 0), 10)
        if center_x is not None:
            cpts = np.column_stack([center_x, center_y]).astype(np.int32)
            cv2.polylines(overlay, [cpts], False, (0, 0, 255), 8)

        unwarped = cv2.warpPerspective(overlay, self.Minv, (w, h))
        base = frame if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        out = cv2.addWeighted(base, 1.0, unwarped, 1.0, 0)

        txt = "L:%s R:%s" % ("Y" if info["left_tracked"] else "-",
                             "Y" if info["right_tracked"] else "-")
        if info["offset"] is not None:
            txt += "  offset %+.2f  heading %+.1f deg" % (info["offset"], info["heading_deg"] or 0.0)
        cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(out, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Debug view: bird's-eye mask + search windows + fitted curves.
        dbg = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        for x0, y0, x1, y1 in windows:
            cv2.rectangle(dbg, (x0, y0), (x1, y1), (255, 200, 0), 1)
        dbg = cv2.addWeighted(dbg, 1.0, overlay, 0.8, 0)
        self.last_debug = dbg
        return out



# Grayscale-only lane detector (no color detection). Tune values here if
# needed; open /video_feed_debug to see what the detector "sees".
lane_detector = LaneDetector(
    min_contrast=18,      # raise if the floor texture is picked up as lines
    min_line_width=5,     # raise if grout lines show up in the debug view
    max_gap_windows=4,    # how big a break in a line to bridge
    smoothing=0.45,       # lower = steadier, higher = faster to react
)


# --- CAMERA STREAMING ---
class VideoCamera:
    def __init__(self, detector):
        self.video = cv2.VideoCapture(0)
        self.detector = detector
        self.grabbed, self.frame = self.video.read()
        self.frame_id = 0
        self.running = True
        self.lock = threading.Lock()
        self.detect_lock = threading.Lock()
        self._processed_id = -1
        self._lane_jpeg = None
        self._debug_jpeg = None
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def __del__(self):
        self.running = False
        if self.video.isOpened():
            self.video.release()

    def update(self):
        while self.running:
            if self.video.isOpened():
                grabbed, frame = self.video.read()
                with self.lock:
                    self.grabbed = grabbed
                    self.frame = frame
                    self.frame_id += 1
            time.sleep(0.01)

    def _latest(self):
        with self.lock:
            if not self.grabbed or self.frame is None:
                return None, None
            return self.frame.copy(), self.frame_id

    def get_raw_frame(self):
        frame, _ = self._latest()
        if frame is None:
            return None
        ret, jpeg = cv2.imencode('.jpg', frame)
        return jpeg.tobytes()

    def _process_latest(self):
        """Run the detector once per new camera frame, shared by all viewers.

        The detector remembers previous frames (that is how it bridges breaks),
        so it must see each frame once, in order - not once per browser tab.
        """
        frame, fid = self._latest()
        if frame is None:
            return
        with self.detect_lock:
            if fid == self._processed_id:
                return
            processed, _info = self.detector.process(frame)
            self._lane_jpeg = cv2.imencode('.jpg', processed)[1].tobytes()
            if self.detector.last_debug is not None:
                self._debug_jpeg = cv2.imencode('.jpg', self.detector.last_debug)[1].tobytes()
            self._processed_id = fid

    def get_lane_frame(self):
        self._process_latest()
        return self._lane_jpeg

    def get_debug_frame(self):
        self._process_latest()
        return self._debug_jpeg


pi_camera = VideoCamera(lane_detector)


def gen_frames(frame_provider):
    while True:
        frame = frame_provider()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.02)   # don't spin the CPU between camera frames


@app.route('/video_feed_lanes')
def video_feed_lanes():
    return Response(gen_frames(pi_camera.get_lane_frame),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_raw')
def video_feed_raw():
    return Response(gen_frames(pi_camera.get_raw_frame),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_debug')
def video_feed_debug():
    """Bird's-eye view of the line mask, search windows and fitted lanes."""
    return Response(gen_frames(pi_camera.get_debug_frame),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/lane_status')
def lane_status():
    """Latest detection result.

    offset: lane center relative to the robot, about -1 (far left) .. +1 (far right)
    heading_deg: direction of the center line; + = bending right
    """
    pi_camera._process_latest()
    return jsonify(lane_detector.last_info)


# --- ROBOT CONTROL ---
class Robot:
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

    def stop_motors(self):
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
        print(f"Moving Forward at speed {speed}")
        self.pwm.setDutycycle(self.PWMA, speed + 5)
        self.pwm.setLevel(self.AIN1, 0)
        self.pwm.setLevel(self.AIN2, 1)
        self.pwm.setDutycycle(self.PWMB, speed)
        self.pwm.setLevel(self.BIN1, 0)
        self.pwm.setLevel(self.BIN2, 1)

    def move_backward(self, speed=45):
        print(f"Moving Backward at speed {speed}")
        self.pwm.setDutycycle(self.PWMA, speed)
        self.pwm.setLevel(self.AIN1, 1)
        self.pwm.setLevel(self.AIN2, 0)
        self.pwm.setDutycycle(self.PWMB, speed + 7)
        self.pwm.setLevel(self.BIN1, 1)
        self.pwm.setLevel(self.BIN2, 0)

    def turn(self, direction, speed=45):
        if direction == "right":
            print(f"Turning Right at speed {speed}")
            self.pwm.setDutycycle(self.PWMA, speed)
            self.pwm.setLevel(self.AIN1, 0)
            self.pwm.setLevel(self.AIN2, 1)
            self.pwm.setDutycycle(self.PWMB, speed)
            self.pwm.setLevel(self.BIN1, 1)
            self.pwm.setLevel(self.BIN2, 0)
        elif direction == "left":
            print(f"Turning Left at speed {speed}")
            self.pwm.setDutycycle(self.PWMA, speed)
            self.pwm.setLevel(self.AIN1, 1)
            self.pwm.setLevel(self.AIN2, 0)
            self.pwm.setDutycycle(self.PWMB, speed)
            self.pwm.setLevel(self.BIN1, 0)
            self.pwm.setLevel(self.BIN2, 1)
        else:
            raise ValueError("Direction must be 'left' or 'right'")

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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)
