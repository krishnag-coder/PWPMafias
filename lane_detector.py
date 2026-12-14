# Finds the lane tape in camera frames and works out the driving path
#
# How it works, step by step:
#   1. Black and white: the camera picture is turned into a black-and-white (grayscale) picture.
#      No color detection is used. BW_CHANNEL chooses how (normal gray, or one color channel).
#   2. Bird's-eye view: the black-and-white picture is warped so the floor is seen from above
#   3. Tape pixels: tape is lighter (or darker, see TAPE_SHADE) than the floor right around it.
#      Those pixels become white, everything else black. Thin grout lines, specks and wide
#      objects are removed.
#   4. Lane lines: search windows follow each tape line, and every pair of lines is tested
#      against the lane model (parallel, 18 inches apart) to pick the left and right lines
#   5. Other tape: any tape that is not part of the two lane lines (crossbars, the end of a
#      sharp bend) gets its own line traced along it, and pieces that continue a lane line join it
#   6. Curves: every line is fitted with a parametric polynomial, x(s) and y(s) along its length,
#      so it can follow a bend in any direction, even one that turns sideways or back
#   7. Center line from the pair, or from one line when only one is visible
#   8. Overlay: green lines on every piece of tape, the red center line, drawn on the
#      black-and-white picture (FEED_STYLE = "bw") or on the camera picture ("color")

# Imports OpenCV for computer vision, image processing, and camera capture
import cv2

# Imports NumPy for fast array and mathematical operations on image pixels
import numpy as np

# Imports deque to keep a rolling list of recent width measurements
from collections import deque

# Imports math for quick calculations on single numbers
import math

from robot_config import (CALIB_TILE, LANE_HOMOGRAPHY, MIN_CONTRAST, BW_CHANNEL, TAPE_SHADE,
                          BW_SENSITIVITY, FEED_STYLE, MAX_POLY_DEGREE, TILE_INCHES, TAPE_WIDTH_INCHES,
                          LANE_WIDTH_CENTER_INCHES, LANE_MODE, BEV_WIDTH_INCHES,
                          BEV_DEPTH_INCHES, PX_PER_INCH, LOOKAHEAD_INCHES)


# Helper function that ensures an integer is odd (required for certain morphological kernels)
def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


# Fits a straight line y = a*x + b that ignores a few bad measurements (returns a, b)
def _robust_line(x, y):
    a, b = np.polyfit(x, y, 1)
    for _ in range(2):
        r = np.abs(y - (a * x + b))
        keep = r <= max(2.5 * np.median(r), 1.0)
        if keep.sum() < 5:
            break
        a, b = np.polyfit(x[keep], y[keep], 1)
    return a, b


# Spreads the points of a line out evenly, one every "step" pixels along the line
def _resample(pts, step):
    if pts is None or len(pts) < 2:
        return pts
    seg = np.hypot(*np.diff(pts, axis=0).T)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    if dist[-1] < step:
        return pts[[0, -1]].astype(np.float64)
    s = np.arange(0.0, dist[-1] + 1e-6, step)
    return np.column_stack([np.interp(s, dist, pts[:, 0]), np.interp(s, dist, pts[:, 1])])


# Smooths a line with a moving average so small wobbles disappear (the two ends stay in place)
def _smooth(pts, k=5):
    if pts is None or len(pts) < k:
        return pts
    pad = k // 2
    padded = np.vstack([np.repeat(pts[:1], pad, 0), pts, np.repeat(pts[-1:], pad, 0)])
    kernel = np.ones(k) / k
    return np.column_stack([np.convolve(padded[:, i], kernel, "valid") for i in (0, 1)])


# Length of a line in pixels
def _length(pts):
    if pts is None or len(pts) < 2:
        return 0.0
    return float(np.hypot(*np.diff(pts, axis=0).T).sum())


# Fits a smooth curve through the points of a line using a PARAMETRIC POLYNOMIAL:
# x and y are each a polynomial of s, the distance travelled along the line (0 at the start, 1 at
# the end). Unlike x = f(y), this can follow a bend in any direction, even one that turns sideways
# or comes back. The lowest degree (1 = straight, 2 = one bend, 3-4 = S-bends) that follows the
# points to within "tolerance" pixels is used.
def _poly_curve(pts, max_degree, tolerance, spacing=4.0):
    if pts is None or len(pts) < 4:
        return pts
    pts = _resample(pts, spacing)
    if pts is None or len(pts) < 4:
        return pts
    dist = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    if dist[-1] <= 0:
        return pts
    s = dist / dist[-1]
    best = pts
    for degree in range(1, max_degree + 1):
        if len(pts) <= degree + 2:
            break
        cx = np.polyfit(s, pts[:, 0], degree)
        cy = np.polyfit(s, pts[:, 1], degree)
        fitted = np.column_stack([np.polyval(cx, s), np.polyval(cy, s)])
        best = fitted
        if np.sqrt(np.mean(((fitted - pts) ** 2).sum(1))) <= tolerance:
            break
    return best


# Class responsible for processing camera frames, warping perspectives, and tracking lines
class LaneDetector:
    def __init__(self,
                 calib_tile=CALIB_TILE,
                 lane_homography=LANE_HOMOGRAPHY,
                 mode=LANE_MODE,
                 tile_inches=TILE_INCHES,
                 tape_inches=TAPE_WIDTH_INCHES,
                 lane_inches=LANE_WIDTH_CENTER_INCHES,
                 px_per_inch=PX_PER_INCH,
                 bev_inches=(BEV_WIDTH_INCHES, BEV_DEPTH_INCHES),
                 min_contrast=MIN_CONTRAST,
                 bw_channel=BW_CHANNEL,
                 tape_shade=TAPE_SHADE,
                 bw_sensitivity=BW_SENSITIVITY,
                 feed_style=FEED_STYLE,
                 max_poly_degree=MAX_POLY_DEGREE,
                 lookahead_inches=LOOKAHEAD_INCHES,
                 lane_width_tiles=None,
                 tape_width_tiles=None):

        # Older settings in tiles are turned into inches
        if lane_width_tiles is not None:
            lane_inches = lane_width_tiles * tile_inches
        if tape_width_tiles is not None:
            tape_inches = tape_width_tiles * tile_inches

        # Store input calibration tile points as float32 array
        self.calib = np.float32(calib_tile)

        # Calibration made from the lane itself (replaces the tile calibration when present)
        self.lane_h = None if lane_homography is None else np.array(lane_homography, dtype=np.float64)

        # Which way of working out the middle line is used: "A", "B" or "C"
        self.mode = str(mode).upper()

        # Pixels per inch in the bird's-eye view, and the size of one tile in pixels
        self.ppi = float(px_per_inch)
        self.tile = tile_inches * self.ppi

        # Set bird's-eye view width and height
        self.bw, self.bh = int(bev_inches[0] * self.ppi), int(bev_inches[1] * self.ppi)

        # The known lane width (middle of tape to middle of tape) in bird's-eye pixels
        self.W0 = lane_inches * self.ppi
        self.W = self.W0

        # Allowed range for the measured gap between the two lines
        self.W_min, self.W_max = 0.6 * self.W0, 1.6 * self.W0

        # Store minimum brightness contrast requirement
        self.min_contrast = min_contrast

        # Black-and-white settings (see robot_config.py)
        self.bw_channel = bw_channel
        self.tape_shade = tape_shade
        self.bw_sensitivity = float(bw_sensitivity)
        self.feed_style = feed_style


        # Tape width in pixels
        self.tape_px = tape_inches * self.ppi

        # Sliding window search parameters for tracking lane lines
        self.win_h = 16                                   # Height of each individual search window
        self.margin = max(24, int(3 * self.tape_px))      # Horizontal search half-width around expected line position
        self.min_pix = max(20, int(0.35 * self.win_h * self.tape_px))  # Tape pixels needed to confirm a hit
        self.max_miss = 3           # Maximum consecutive empty windows allowed before giving up
        self.min_points = 4         # Minimum valid windows required to accept a detected line
        self.strip_frac = 0.45      # Lower part of the bird's-eye view searched for where lines start
        self.alpha = 0.75           # Smoothing factor for line fits (1.0 = no smoothing, lower = steadier)
        self.hold_frames = 5        # Number of frames to hold a line in memory after temporarily losing sight
        self.lookahead = lookahead_inches * self.ppi

        # Curves: highest polynomial degree, and how closely the curve must follow the tape (pixels)
        self.max_poly_degree = int(max_poly_degree)
        self.poly_tolerance = max(2.0, 0.25 * self.tape_px)
        self.used_objects = set()

        # Tracing settings for tape that is not part of the lane lines: a circle slides along it
        self.t_step = max(4.0, 0.6 * self.tape_px)                # How far the circle moves each step
        self.t_radius = int(round(max(6.0, 1.2 * self.tape_px)))  # Radius of the search circle
        self.t_min_pix = int(0.25 * self.tape_px * 2 * self.t_radius)
        self.max_turn = math.radians(40)                          # Sharpest turn allowed in one step
        self.min_piece = 2.5 * self.tape_px                       # Shortest tape piece that gets a line

        # Rolling width measurements used by modes B and C
        self.bev_widths = deque(maxlen=600)   # (y, width) in the bird's-eye view
        self.img_widths = deque(maxlen=600)   # (row, width) in the camera image

        # Initialize internal state variables
        self._size = None
        self.fits = [None, None]    # Stores the fitted polynomials for [left_line, right_line]
        self.missed = [0, 0]
        self.last_center = None
        self.last_center_img = None
        self.last_info = {}
        self.last_debug = None
        self.want_debug = False
        self.prev_mask = None
        self.objects = []
        self.rail_lines = [None, None]
        self.rail_seen = [None, None]
        self.last_tape_lines_img = []
        self.last_bw = None          # black-and-white picture (camera view), plain
        self.last_bw_lines = None    # black-and-white picture (camera view) with the lines drawn

    # Changes the middle line mode while running and clears what was learned
    def set_mode(self, mode):
        self.mode = str(mode).upper()
        self.bev_widths.clear()
        self.img_widths.clear()
        self.reset()

    # Changes the black-and-white settings while running
    def set_bw(self, channel=None, shade=None, sensitivity=None, feed=None):
        if channel in ("gray", "red", "green", "blue"):
            self.bw_channel = channel
        if shade in ("light", "dark", "both"):
            self.tape_shade = shade
        if sensitivity is not None:
            self.bw_sensitivity = float(max(1.0, min(12.0, sensitivity)))
        if feed in ("bw", "color"):
            self.feed_style = feed
        self.reset()

    # Turns the camera picture into a black-and-white (grayscale) picture, the chosen way
    def to_gray(self, frame):
        if frame.ndim == 2:
            return frame
        if self.bw_channel == "red":
            return np.ascontiguousarray(frame[:, :, 2])
        if self.bw_channel == "green":
            return np.ascontiguousarray(frame[:, :, 1])
        if self.bw_channel == "blue":
            return np.ascontiguousarray(frame[:, :, 0])
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Changes the calibration while running (clicking a tile clears any lane auto-calibration)
    def set_calibration(self, calib_tile):
        self.calib = np.float32(calib_tile)
        self.lane_h = None
        self._size = None
        self.bev_widths.clear()
        self.img_widths.clear()

    # Sets up the perspective transform matrix to convert camera frames into a top-down bird's-eye view
    def _geometry(self, w, h):
        # Check if frame dimensions have changed; if not, skip recalculation
        if self._size == (w, h):
            return

        # Update cached frame dimensions
        self._size = (w, h)

        if self.lane_h is not None:
            # Use the calibration made from the lane itself
            M0 = self.lane_h.copy()
        else:
            # Scale calibration fractions to actual image pixel coordinates
            src = self.calib * np.float32([w, h])
            t = self.tile

            # Define destination square coordinates for the perspective transform
            dst = np.float32([[0, 0], [t, 0], [t, t], [0, t]])

            # Compute the raw perspective transformation matrix
            M0 = cv2.getPerspectiveTransform(src, dst)

        # Aligns the bottom-center of the camera view with the bottom-center of the bird's-eye grid (robot position)
        bc = cv2.perspectiveTransform(np.float32([[[w / 2.0, h - 1.0]]]), M0)[0, 0]
        T = np.array([[1, 0, self.bw / 2.0 - bc[0]],
                      [0, 1, self.bh - 2.0 - bc[1]],
                      [0, 0, 1]], dtype=np.float64)

        # Combine translation and perspective matrices
        self.M0 = M0
        self.M = T @ M0

        # Compute inverse matrix to map bird's-eye coordinates back to camera view
        self.Minv = np.linalg.inv(self.M)

        # Define robot position coordinates at bottom-center of bird's-eye view
        self.robot = np.array([self.bw / 2.0, self.bh - 2.0])

        # Precomputes valid regions within the perspective warp to ignore out-of-bounds areas
        ones = np.full((h, w), 255, np.uint8)
        valid = cv2.warpPerspective(ones, self.M, (self.bw, self.bh),
                                    flags=cv2.INTER_NEAREST, borderValue=0)
        self.valid = cv2.erode(valid, np.ones((5, 5), np.uint8)) > 0
        self.valid_sample = self.valid.copy()
        self.valid_sample[:, ::2] = False

        # Filter sizes come from the real tape width:
        # the top-hat / black-hat window must be clearly wider than the tape, or only the tape edges are found
        h_ = _odd(max(self.tile * 0.165, self.tape_px * 2.5))
        self.hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_, h_))
        # The thin-line filter removes grout lines, which are much thinner than the tape
        t = max(3, int(round(self.tape_px * 0.45)) | 1)
        self.thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area = max(0.5 * self.tile, 2.0 * self.tape_px * self.tape_px)
        self.valid_u8 = self.valid.astype(np.uint8) * 255
        e = max(3, self.hat_kernel.shape[0] // 3)
        self.valid_inner = cv2.erode(self.valid_u8, np.ones((e, e), np.uint8)) > 0
        # The brightness filter is not reliable right at the edges of the bird's-eye picture either
        k = self.hat_kernel.shape[0] // 2 + 1
        self.valid_inner[:k, :] = False
        self.valid_inner[:, :k] = False
        self.valid_inner[:, -k:] = False
        self.color_sample = np.zeros_like(self.valid)
        self.color_sample[::4, ::4] = self.valid[::4, ::4]
        # Round filter for removing wide objects (only used when one is in view);
        # a square filter for the floor sample because OpenCV runs square ones much faster
        b = _odd(self.tape_px * 3.2)
        self.blob_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (b, b))
        g = _odd(self.tape_px * 1.0)
        self.ground_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (g, g))
        r = self.t_radius
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        self.disk = np.where((xx * xx + yy * yy) <= r * r, 255, 0).astype(np.uint8)
        self.fits = [None, None]
        self.missed = [0, 0]

    # Tape found by brightness: darker or lighter than the floor right around it
    def _brightness_mask(self, bev):

        # Removes thin grout lines and marble patterns using morphological opening and closing operations
        pre = cv2.morphologyEx(bev, cv2.MORPH_CLOSE, self.thin_kernel)
        pre = cv2.morphologyEx(pre, cv2.MORPH_OPEN, self.thin_kernel)

        # Apply Gaussian blur to smooth pixel intensity transitions
        g = cv2.GaussianBlur(pre, (3, 3), 0)

        # Applies top-hat and black-hat filters to detect features darker or lighter than their immediate surroundings
        dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.hat_kernel)
        light = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.hat_kernel)

        # Keep light tape, dark tape, or both (TAPE_SHADE)
        # Right at the very edge of the camera's view the comparison is not reliable, so it is skipped
        if self.tape_shade == "light":
            diff = light
        elif self.tape_shade == "dark":
            diff = dark
        else:
            diff = cv2.max(dark, light)
        diff = diff.copy()
        diff[~self.valid_inner] = 0

        # Dynamically calculates an adaptive contrast threshold based on current floor texture statistics
        hist = np.bincount(diff[self.valid_sample], minlength=256)
        half = hist.sum() / 2.0
        med = int(np.searchsorted(np.cumsum(hist), half))
        dev = np.abs(np.arange(256) - med)
        mad = int(np.searchsorted(np.cumsum(np.bincount(dev, weights=hist, minlength=256)), half)) + 1
        thr = max(self.min_contrast, med + self.bw_sensitivity * mad)
        mask = np.where(diff > thr, 255, 0).astype(np.uint8)

        # Filters out tiny speckle noise by analyzing connected component blob sizes
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_area
        keep[0] = False
        mask = np.where(keep[labels], 255, 0).astype(np.uint8)

        # Apply closing to fill small gaps inside the tape mask
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

    # Generates the black-and-white tape mask: white = tape, black = everything else
    def tape_mask(self, bev):
        mask = self._brightness_mask(bev)

        # Remove solid objects that are much wider than tape (shoes, boxes, round markers),
        # but keep tape that runs right next to them
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        core = (dist > 1.4 * self.tape_px).astype(np.uint8) * 255
        if core.any():
            mask[cv2.dilate(core, self.blob_kernel) > 0] = 0
        return mask & self.valid_u8

    # Finds where the left and right tape lines start
    # With an 18 inch lane the camera often cannot see the tape right in front of the robot,
    # so the whole lower part of the bird's-eye view is searched, not just the bottom rows
    def _start_candidates(self, mask):
        y0 = int(self.bh * (1.0 - self.strip_frac))
        strip = mask[y0:self.bh - 1] > 0

        # Compute column-wise sum of pixels to create a histogram
        hist = strip.sum(axis=0).astype(np.float32)
        hist = cv2.blur(hist.reshape(1, -1), (_odd(max(3, self.tape_px * 0.5)), 1)).ravel()
        thr = 12.0
        cands = {"L": [], "R": []}

        # Find up to 6 strongest column peaks on left and right sides
        half_tape = max(2, int(self.tape_px / 2))
        for _ in range(6):
            x = int(np.argmax(hist))
            if hist[x] < thr:
                break
            # Start from the lowest tape pixel in this column, which is closest to the robot
            col = strip[:, max(0, x - half_tape):x + half_tape + 1].any(axis=1)
            y = y0 + int(np.nonzero(col)[0].max()) if col.any() else self.bh - 2
            cands["L" if x < self.robot[0] else "R"].append((x, y))
            # Clear out the neighborhood around this peak to find other separate peaks
            hist[max(0, x - self.margin):x + self.margin + 1] = 0
        return cands

    # Slides search windows progressively upward from the starting point to track a single tape line
    def _follow(self, mask, x_start, y_start):
        pts = []
        x, vel, miss = float(x_start), 0.0, 0
        y = int(min(self.bh - 2, y_start + self.win_h // 2))

        # Loop upward row by row within window height steps until reaching the top of the view
        while y - self.win_h >= 0:
            y0 = y - self.win_h
            cx = x + vel

            # Check if expected window center is within valid bounds
            if not (0 <= cx < self.bw):
                break
            if not self.valid[(y0 + y) // 2, int(cx)]:
                # Before the line is found, keep moving up into the part the camera can see
                if not pts:
                    y = y0
                    continue
                break

            # Define horizontal search boundaries for the current window
            xa, xb = int(max(0, cx - self.margin)), int(min(self.bw, cx + self.margin + 1))

            # Find non-zero pixel coordinates inside the search window box
            ys, xs = np.nonzero(mask[y0:y, xa:xb])

            # If enough pixels are found, update window center position
            if len(xs) >= self.min_pix:
                nx = float(xs.mean() + xa)
                vel = float(np.clip(0.6 * vel + 0.4 * (nx - x), -self.win_h, self.win_h))
                x = nx
                pts.append((x, (y0 + y) / 2.0))
                miss = 0
            else:
                # If window is empty, count as a miss and coast straight ahead
                miss += 1
                if miss > self.max_miss:
                    break
                x = cx
            y = y0
        return np.array(pts).reshape(-1, 2)

    # Decides whether a line starting at (x, y) is the left or the right lane line
    # Lines from the last frames are used first, so a lone line keeps its correct side
    # even when the robot has drifted so far that the line crosses in front of the camera
    def _side_of(self, x, y):
        prev = [None if f is None else float(np.polyval(f["c"], y)) for f in self.fits]
        if prev[0] is not None and prev[1] is not None:
            return 0 if abs(x - prev[0]) <= abs(x - prev[1]) else 1
        for i in (0, 1):
            if prev[i] is not None:
                if abs(x - prev[i]) < 0.4 * self.W0:
                    return i
                return 0 if x < prev[i] else 1
        return 0 if x < self.robot[0] else 1

    # Object model pairing: how well two followed lines fit the lane model
    # (one lane width apart, staying parallel, and close to where the lane lines were before).
    # Returns (cost, left_line, right_line) or None if they cannot be a lane pair.
    def _pair_cost(self, a, b):
        top = max(a[:, 1].min(), b[:, 1].min())
        bottom = min(a[:, 1].max(), b[:, 1].max())
        if bottom - top < 2 * self.win_h:
            return None
        ys = np.linspace(bottom, top, 6)
        xa = np.interp(ys, a[::-1, 1], a[::-1, 0])
        xb = np.interp(ys, b[::-1, 1], b[::-1, 0])
        if np.median(xb - xa) < 0:
            a, b, xa, xb = b, a, xb, xa
        # Gap measured straight across the lane (corrected for the lines' slant)
        slope = (np.gradient(xa, ys) + np.gradient(xb, ys)) / 2.0
        gap = (xb - xa) / np.sqrt(1.0 + slope ** 2)
        g = float(np.median(gap))
        if not (self.W_min <= g <= self.W_max):
            return None
        spread = float(np.ptp(gap))
        if spread > 0.35 * self.W0:
            return None
        cost = abs(g - self.W0) / self.W0 + spread / self.W0
        cost -= 0.001 * (len(a) + len(b)) * self.win_h / self.tile
        # Prefer the pair that matches the lane lines from the last frames
        for line, f in ((a, self.fits[0]), (b, self.fits[1])):
            if f is not None:
                d = abs(float(np.polyval(f["c"], line[0, 1])) - line[0, 0])
                cost += 0.5 * min(d / self.W0, 1.0)
        return cost, a, b

    # Finds both left and right lane lines: follows every start point, then pairs them
    def _find_lines(self, mask):
        cands = self._start_candidates(mask)
        allc = cands["L"] + cands["R"]
        followed = []
        for x, y in sorted(allc, key=lambda c: abs(c[0] - self.robot[0])):
            pts = self._follow(mask, x, y)
            if len(pts) >= self.min_points:
                followed.append(pts)

        # Test every pair against the lane model and keep the best
        best = None
        for i in range(len(followed)):
            for j in range(i + 1, len(followed)):
                res = self._pair_cost(followed[i], followed[j])
                if res is not None and (best is None or res[0] < best[0]):
                    best = res
        if best is not None:
            return [best[1], best[2]]

        # No pair: keep the best single line, on the side it belongs to
        lines = [None, None]
        for pts in followed:
            i = self._side_of(pts[0, 0], pts[0, 1])
            if lines[i] is None or len(pts) > len(lines[i]):
                lines[i] = pts
        if lines[0] is not None and lines[1] is not None:
            # Two lines that do not fit the lane model: keep the one that matches the history,
            # or the longer one
            keep = 0 if len(lines[0]) >= len(lines[1]) else 1
            for i in (0, 1):
                f = self.fits[i]
                if f is not None and abs(float(np.polyval(f["c"], lines[i][0, 1])) - lines[i][0, 0]) < 0.25 * self.W0:
                    keep = i
                    break
            lines[1 - keep] = None
        return lines

    # Follows a piece of tape by sliding a circle along it from one end, in any direction
    def _trace(self, comp, start, direction):
        r = self.t_radius
        padded = cv2.copyMakeBorder(comp, r, r, r, r, cv2.BORDER_CONSTANT, value=0)
        visited = np.zeros_like(padded)
        p = np.array(start, dtype=np.float64)
        d = np.array(direction, dtype=np.float64)
        d /= np.linalg.norm(d) + 1e-9
        pts = [p.copy()]
        cos_t, sin_t = math.cos(self.max_turn), math.sin(self.max_turn)
        miss = 0
        h, w = comp.shape
        for _ in range(int(4 * (self.bw + self.bh) / self.t_step)):
            # Mark the part already followed, so the circle never goes backwards
            cv2.circle(visited, (int(round(p[0])) + r, int(round(p[1])) + r), int(0.8 * r), 255, -1)
            q = p + d * self.t_step
            xi, yi = int(round(q[0])), int(round(q[1]))
            if not (0 <= xi < w and 0 <= yi < h):
                break
            win = cv2.bitwise_and(padded[yi:yi + 2 * r + 1, xi:xi + 2 * r + 1], self.disk)
            win = cv2.bitwise_and(win, cv2.bitwise_not(visited[yi:yi + 2 * r + 1, xi:xi + 2 * r + 1]))
            m = cv2.moments(win, binaryImage=True)
            if m["m00"] >= self.t_min_pix:
                c = np.array([m["m10"] / m["m00"] + xi - r, m["m01"] / m["m00"] + yi - r])
                nd = c - p
                n = math.hypot(nd[0], nd[1])
                if n < 0.3 * self.t_step:
                    break
                nd /= n
                # Limit how sharply the direction can change in one step
                if nd @ d < cos_t:
                    side = 1.0 if (d[0] * nd[1] - d[1] * nd[0]) >= 0 else -1.0
                    nd = np.array([d[0] * cos_t - side * d[1] * sin_t,
                                   side * d[0] * sin_t + d[1] * cos_t])
                d = nd
                p = c
                pts.append(p.copy())
                miss = 0
            else:
                # A short gap: keep going straight
                miss += 1
                if miss > 2:
                    break
                p = q
        return np.array(pts)

    # Finds every piece of tape that is NOT already covered by the lane lines
    # (crossbars, T-junctions, the part of a sharp bend past where the lane line stops)
    # and traces a curved line along the middle of each one
    def _other_tape(self, mask):
        rest = mask.copy()
        for f in self.fits:
            if f is not None:
                pts = self._seen_pts(f)
                if len(pts) >= 2:
                    cv2.polylines(rest, [pts.round().astype(np.int32)], False, 0,
                                  max(3, int(2.6 * self.tape_px)))
        objects = []
        n, labels, stats, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        rob = self.robot
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < self.min_area:
                continue
            pad = self.t_radius
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(self.bw, x + w + pad), min(self.bh, y + h + pad)
            comp = np.where(labels[y0:y1, x0:x1] == i, 255, 0).astype(np.uint8)
            remaining = comp
            for _ in range(3):
                ys, xs = np.nonzero(remaining)
                if len(xs) < self.min_area:
                    break
                pts = np.column_stack([xs, ys]).astype(np.float64)
                # Main direction of this piece of tape, and its two ends
                mean = pts.mean(0)
                axis = np.linalg.eigh(np.cov((pts - mean).T))[1][:, -1]
                proj = (pts - mean) @ axis
                e1, e2 = pts[proj.argmin()], pts[proj.argmax()]
                # Start from the end closest to the robot
                if np.hypot(*(e2 + [x0, y0] - rob)) < np.hypot(*(e1 + [x0, y0] - rob)):
                    e1, e2 = e2, e1
                direction = e2 - e1
                line = self._trace(remaining, e1, direction)
                if _length(line) < self.min_piece:
                    break
                line = _smooth(_resample(line, 4.0))
                objects.append(line + [x0, y0])
                # Remove what this line covered and look for another branch in the same piece
                cover = np.zeros_like(remaining)
                cv2.polylines(cover, [line.round().astype(np.int32)], False, 255,
                              max(3, int(2.0 * self.tape_px)))
                remaining = cv2.bitwise_and(remaining, cv2.bitwise_not(cover))
        return objects

    # Fits a polynomial curve through the detected window coordinate points
    def _fit(self, pts):
        if pts is None or len(pts) < self.min_points:
            return None
        n = len(pts)

        # Choose polynomial degree based on number of points collected
        deg = 3 if n >= 10 else 2 if n >= 6 else 1

        # Fit polynomial coefficients x = f(y)
        c = np.polyfit(pts[:, 1], pts[:, 0], deg)
        c = np.concatenate([np.zeros(4 - len(c)), c])
        return {"c": c, "top": float(pts[:, 1].min() - self.win_h / 2.0),
                "bottom": float(pts[:, 1].max())}

    # Blends new curve fits with historical data to prevent jerky frame-to-frame movement
    def _update(self, i, new):
        if new is not None:
            old = self.fits[i]
            if old is not None:
                a = self.alpha
                # Blend old and new coefficients using alpha smoothing factor
                new = {"c": a * new["c"] + (1 - a) * old["c"],
                       "top": a * new["top"] + (1 - a) * old["top"],
                       "bottom": a * new["bottom"] + (1 - a) * old["bottom"]}
            self.fits[i] = new
            self.missed[i] = 0
        else:
            # Increment missed frame counter if line wasn't detected
            self.missed[i] += 1
            if self.missed[i] > self.hold_frames:
                self.fits[i] = None

    # Generates pixel points along a fitted curve, from the robot up to where the tape was last seen
    # Below the lowest seen point the line is continued straight, so the curve cannot swing wildly
    def _curve_pts(self, f):
        ys = np.arange(self.bh - 2.0, f["top"], -4.0)
        xs = np.polyval(f["c"], ys)
        yb = min(f["bottom"], self.bh - 2.0)
        below = ys > yb
        if below.any():
            xb = np.polyval(f["c"], yb)
            sb = np.polyval(np.polyder(f["c"]), yb)
            xs[below] = xb + sb * (ys[below] - yb)
        return np.column_stack([xs, ys])

    # Builds each lane line as a list of points: the fitted line from the robot up to where it was
    # seen, then any other tape pieces that clearly continue it (past a gap, or around a sharp bend)
    def _build_rail_lines(self):
        rails, seen_rails = [], []
        used = set()
        for f in self.fits:
            if f is None:
                rails.append(None)
                seen_rails.append(None)
                continue
            line = self._curve_pts(f)
            seen = self._seen_pts(f)
            for _ in range(4):
                if len(line) < 3:
                    break
                end = line[-1]
                t_end = line[-1] - line[-3]
                t_end /= np.linalg.norm(t_end) + 1e-9
                best = None
                for k, o in enumerate(self.objects):
                    if k in used or len(o) < 3:
                        continue
                    for oo in (o, o[::-1]):
                        gap = oo[0] - end
                        g = float(np.hypot(*gap))
                        if g > 1.1 * self.tile:
                            continue
                        t_o = oo[2] - oo[0]
                        t_o /= np.linalg.norm(t_o) + 1e-9
                        # The piece must start roughly where the line is heading, and point the same way
                        if g > 2 * self.tape_px and (gap / g) @ t_end < math.cos(math.radians(50)):
                            continue
                        if t_o @ t_end < math.cos(math.radians(60)):
                            continue
                        if best is None or g < best[0]:
                            best = (g, k, oo)
                if best is None:
                    break
                used.add(best[1])
                line = np.vstack([line, best[2]])
                seen = np.vstack([seen, best[2]]) if len(seen) else best[2]
            # One smooth parametric polynomial curve through the whole lane line, including any
            # joined pieces, so it follows the bend in whatever direction it goes
            rails.append(_poly_curve(line, self.max_poly_degree, self.poly_tolerance))
            seen_rails.append(_poly_curve(seen, self.max_poly_degree, self.poly_tolerance)
                              if len(seen) >= 2 else None)
        self.used_objects = used
        self.rail_seen = seen_rails
        return rails

    # Points of a lane line only where the tape was actually seen (no extension toward the robot)
    def _seen_pts(self, f):
        pts = self._curve_pts(f)
        return pts[(pts[:, 1] >= f["top"]) & (pts[:, 1] <= f["bottom"] + self.win_h / 2.0)]

    # Lane width in bird's-eye pixels at each height y
    # Mode A always uses the known 18 inches; mode B uses what it has measured at each distance
    def _width_at(self, ys):
        ys = np.asarray(ys, float)
        if self.mode == "B" and len(self.bev_widths) >= 40:
            d = np.array(self.bev_widths)
            if np.ptp(d[:, 0]) > 0.15 * self.bh:
                a, b = _robust_line(d[:, 0], d[:, 1])
                return np.clip(a * ys + b, self.W_min, self.W_max)
            return np.full(ys.shape, float(np.clip(np.median(d[:, 1]), self.W_min, self.W_max)))
        return np.full(ys.shape, self.W0)

    # Each visible line moved half a lane width toward the middle, straight out from the line
    def _estimates(self):
        estimates = []
        for i, sign in ((0, 1.0), (1, -1.0)):
            pts = self.rail_lines[i] if self.rail_lines[i] is not None else None
            if pts is None or len(pts) < 3:
                continue
            t = np.gradient(pts, axis=0)
            t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
            normal = np.column_stack([-t[:, 1], t[:, 0]])
            half = self._width_at(pts[:, 1])[:, None] / 2.0
            # "fresh" means the line was seen in this frame, not just remembered from an earlier one
            estimates.append((pts + sign * normal * half, self.missed[i] == 0))
        return estimates

    # Computes the center driving path in the bird's-eye view (modes A and B)
    def _center_path(self):
        estimates = self._estimates()
        if not estimates:
            return None

        # Start from the longer estimate, so the center line reaches as far as the longer line
        # (on a curve the inside line ends early, so the outside line carries the center line on)
        # A line seen in this frame always comes before a remembered one
        estimates.sort(key=lambda e: (e[1], len(e[0])), reverse=True)
        center = estimates[0][0].copy()

        # Where the other line is also seen, average the two estimates
        # A remembered line is only used if it agrees closely with the line seen now
        if len(estimates) == 2:
            other, other_fresh = estimates[1]
            limit = 0.35 * self.W0 if (estimates[0][1] and other_fresh) else 0.12 * self.W0
            d = np.sqrt(((center[:, None, :] - other[None, :, :]) ** 2).sum(-1))
            idx = d.argmin(1)
            close = d[np.arange(len(center)), idx] < limit
            center[close] = (center[close] + other[idx[close]]) / 2.0

        # One smooth parametric polynomial curve for the center line
        center = _poly_curve(center, self.max_poly_degree, self.poly_tolerance)
        return center

    # Turns a line into "x position at each camera image row", for mode C
    def _line_in_image(self, f):
        cam = self._to_cam_f(self._curve_pts(f))
        order = np.argsort(cam[:, 1])
        v, u = cam[order, 1], cam[order, 0]
        keep = np.r_[True, np.diff(v) > 0.5]
        return v[keep], u[keep]

    # Computes the center line in the camera image itself (mode C)
    # Each camera image row is at one distance from the camera, so halfway between the two lines
    # on the same row is the middle of the lane, even if the calibration is a bit off
    def _center_path_image(self):
        L, R = self.fits
        if L is None and R is None:
            return None, None
        h = self._size[1]
        lines = {}
        for i, f in enumerate((L, R)):
            # Use a line seen in this frame; a remembered line is only used if it is the only one
            other = (L, R)[1 - i]
            if f is not None and (self.missed[i] == 0 or other is None):
                v, u = self._line_in_image(f)
                if len(v) >= 3:
                    lines[i] = (v, u)

        rows, xs = [], []
        if 0 in lines and 1 in lines:
            (vl, ul), (vr, ur) = lines[0], lines[1]
            lo, hi = max(vl[0], vr[0]), min(vl[-1], vr[-1])
            if hi - lo > 8:
                vv = np.arange(lo, hi, 3.0)
                xl, xr = np.interp(vv, vl, ul), np.interp(vv, vr, ur)
                good = xr - xl > 4
                rows += list(vv[good]); xs += list(((xl + xr) / 2.0)[good])
                # Remember how wide the lane is on each image row, for when one line is missing
                if self.missed == [0, 0]:
                    for r, wv in zip(vv[good][::4], (xr - xl)[good][::4]):
                        self.img_widths.append((r, wv))

        # Where only one line is seen, use the learned lane width on that row
        model = None
        if len(self.img_widths) >= 40:
            d = np.array(self.img_widths)
            if np.ptp(d[:, 0]) > 0.1 * h:
                model = _robust_line(d[:, 0], d[:, 1])
        for i, sign in ((0, 1.0), (1, -1.0)):
            if i not in lines:
                continue
            v, u = lines[i]
            other = lines.get(1 - i)
            only = np.ones(len(v), bool)
            if other is not None:
                only = (v < other[0][0]) | (v > other[0][-1])
            if not only.any():
                continue
            if model is not None:
                wv = np.maximum(model[0] * v[only] + model[1], 4.0)
                rows += list(v[only]); xs += list(u[only] + sign * wv / 2.0)
            else:
                # Nothing learned yet: fall back to the known width in the bird's-eye view
                return None, None

        if len(rows) < 3:
            return None, None
        rows, xs = np.array(rows), np.array(xs)
        order = np.argsort(-rows)
        img = np.column_stack([xs[order], rows[order]])
        if len(img) >= 5:
            k = np.ones(5) / 5.0
            img[:, 0] = np.convolve(np.pad(img[:, 0], 2, mode="edge"), k, "valid")
        bev = cv2.perspectiveTransform(img.reshape(-1, 1, 2).astype(np.float32), self.M).reshape(-1, 2)
        return bev.astype(np.float64), img

    # Measures the lane width at many heights (used by mode B)
    def _learn_width(self):
        L, R = self.fits
        top = max(L["top"], R["top"])
        bottom = min(L["bottom"], R["bottom"])
        if bottom - top < 3 * self.win_h:
            return
        ys = np.arange(bottom, top, -self.win_h)
        gap = np.polyval(R["c"], ys) - np.polyval(L["c"], ys)
        slope = (np.polyval(np.polyder(L["c"]), ys) + np.polyval(np.polyder(R["c"]), ys)) / 2.0
        gap /= np.sqrt(1.0 + slope ** 2)
        for y, g in zip(ys, gap):
            if self.W_min <= g <= self.W_max:
                self.bev_widths.append((y, g))
        if len(self.bev_widths) >= 10:
            self.W = float(np.median(np.array(self.bev_widths)[:, 1]))

    # Rebuilds the bird's-eye view from the lane itself, using the fact that the lines are a known
    # distance apart. The robot must be on a STRAIGHT section, facing straight along it, with both
    # lines in view. Afterwards both lines appear parallel and exactly the lane width apart.
    # Returns (True, message) or (False, reason).
    def auto_calibrate(self, frames):
        if not frames:
            return False, "no camera frames"
        h, w = frames[-1].shape[:2]
        keep_mode = self.mode
        self.mode = "A"
        lines = {0: [], 1: []}
        for fr in frames:
            self.process(fr)
            for i, f in enumerate(self.fits):
                if f is not None and self.missed[i] == 0:
                    pts = self._curve_pts(f)
                    pts = pts[(pts[:, 1] <= f["bottom"]) & (pts[:, 1] >= f["top"])]
                    if len(pts) >= 6:
                        lines[i].append(self._to_cam_f(pts))
        self.mode = keep_mode
        if not lines[0] or not lines[1]:
            return False, "both lines must be visible (found L:%d R:%d frames)" % (len(lines[0]), len(lines[1]))

        # Fit one straight line u = a*v + b to each tape in the camera image
        fit = []
        for i in (0, 1):
            p = np.vstack(lines[i])
            a, b = _robust_line(p[:, 1], p[:, 0])
            resid = np.percentile(np.abs(p[:, 0] - (a * p[:, 1] + b)), 90)
            if resid > 0.02 * w:
                return False, "the lane does not look straight here (bend of %.0f px)" % resid
            fit.append((a, b, p[:, 1].min(), p[:, 1].max()))
        (aL, bL, loL, hiL), (aR, bR, loR, hiR) = fit

        # Two image rows where both tapes are seen, one near and one far
        v_far, v_near = max(loL, loR), min(hiL, hiR)
        if v_near - v_far < 0.15 * h:
            return False, "not enough of both lines in view"
        v_far += 0.05 * (v_near - v_far)
        v_near -= 0.05 * (v_near - v_far)
        src = np.float32([[aL * v_far + bL, v_far], [aR * v_far + bR, v_far],
                          [aR * v_near + bR, v_near], [aL * v_near + bL, v_near]])

        # Where those rows are in the current bird's-eye view (keeps the current forward scale)
        mids = np.float32([[(src[0, 0] + src[1, 0]) / 2, v_far], [(src[3, 0] + src[2, 0]) / 2, v_near]])
        m = cv2.perspectiveTransform(mids.reshape(-1, 1, 2), self.M0.astype(np.float32)).reshape(-1, 2)
        y_far, y_near = float(m[0, 1]), float(m[1, 1])
        xc = float(m[1, 0])
        if not y_near > y_far:
            return False, "calibration looks upside down, click the tile corners again"
        half = self.W0 / 2.0
        dst = np.float32([[xc - half, y_far], [xc + half, y_far], [xc + half, y_near], [xc - half, y_near]])
        self.lane_h = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        self._size = None
        self.bev_widths.clear()
        self.img_widths.clear()
        self.reset()
        return True, "auto-calibrated from the lane"

    # Main processing loop for incoming camera frames: detects tape, fits curves, and calculates steering info
    def process(self, frame):
        h, w = frame.shape[:2]

        # Initialize or update geometric transformation matrices
        self._geometry(w, h)

        # Step 1: turn the camera picture into black and white (no color detection)
        gray = self.to_gray(frame)

        # Step 2: warp it to a top-down bird's-eye view
        # Areas the camera cannot see are filled by stretching the nearest edge pixels outward
        bev = cv2.warpPerspective(gray, self.M, (self.bw, self.bh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)

        # Step 3: the black-and-white tape mask (white = tape)
        mask = self.tape_mask(bev)
        self.prev_mask = mask

        # Detect individual left and right lane line coordinates
        found = self._find_lines(mask)
        for i in (0, 1):
            self._update(i, self._fit(found[i]))

        # Measure the lane width when both lines are seen in this frame
        if found[0] is not None and found[1] is not None and None not in self.fits:
            self._learn_width()

        # Every other piece of tape gets its own curved line, and pieces that continue a lane line
        # are joined to it
        self.objects = self._other_tape(mask)
        self.rail_lines = self._build_rail_lines()

        # Work out the center line with the chosen mode
        path, path_img = None, None
        if self.mode == "C":
            path, path_img = self._center_path_image()
        if path is None:
            path = self._center_path()
            path_img = None
        self.last_center = path
        self.last_center_img = path_img if path_img is not None else (
            self._to_cam_f(path) if path is not None else None)


        # All green overlay lines in camera image coordinates: the lane lines where the tape was
        # actually seen (with joined pieces), plus every other piece of tape, each as a curve
        lines = [l for l in self.rail_seen if l is not None and len(l) >= 2]
        for k, o in enumerate(self.objects):
            if k not in self.used_objects:
                c = _poly_curve(o, self.max_poly_degree, self.poly_tolerance)
                if c is not None and len(c) >= 2:
                    lines.append(c)
        self.last_tape_lines_img = [self._to_cam_f(l) for l in lines]

        # Build information dictionary summarizing lane status and metrics
        info = {"mode": self.mode,
                "tape_pieces": len(self.last_tape_lines_img),
                "center_found": path is not None,
                "tracking": found[0] is not None or found[1] is not None,
                "offset": None, "offset_inches": None, "heading_deg": None,
                "left_lane": found[0] is not None, "right_lane": found[1] is not None,
                "lane_width_inches": round(self.W / self.ppi, 1)}

        # Calculate offset and heading a set distance ahead along the center path
        if path is not None and len(path) >= 2:
            ys, xs = path[::-1, 1], path[::-1, 0]
            order = np.argsort(ys)
            ys, xs = ys[order], xs[order]
            y_far = max(self.robot[1] - self.lookahead, float(ys[0]))
            x_near = float(np.interp(self.robot[1], ys, xs))
            x_far = float(np.interp(y_far, ys, xs))
            info["offset"] = round((x_far - self.robot[0]) / (self.W0 / 2.0), 3)
            info["offset_inches"] = round((x_far - self.robot[0]) / self.ppi, 1)
            info["heading_deg"] = round(float(np.degrees(
                np.arctan2(x_far - x_near, max(self.robot[1] - y_far, 1.0)))), 1)
        self.last_info = info

        # The black-and-white picture in the camera's view: the tape mask warped back from the
        # bird's-eye view (areas the bird's-eye view does not cover stay black)
        bw = cv2.warpPerspective(mask, self.Minv, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        self.last_bw = bw

        # Draw overlays on the black-and-white picture or on the camera picture (FEED_STYLE)
        out = self._draw(frame if self.feed_style == "color" else bw, path, info)
        self.last_bw_lines = out if self.feed_style != "color" else self._draw(bw, path, info)

        # Render debug bird's-eye view if requested by debug stream clients
        if self.want_debug:
            self._draw_debug(bev, mask, path)
        return out, info

    # Transforms bird's-eye coordinates back into original camera image space (rounded)
    def _to_cam(self, pts):
        return self._to_cam_f(pts).round().astype(np.int32)

    # Transforms bird's-eye coordinates back into original camera image space (exact)
    def _to_cam_f(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Minv).reshape(-1, 2).astype(np.float64)

    # Draws detected lane lines (green) and center path (red) onto the live video frame
    def _draw(self, frame, path, info):
        out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w = out.shape[:2]
        thick = max(3, w // 120)

        # Green curved line on every piece of tape that was found (lane lines and any other tape)
        for line in self.last_tape_lines_img:
            if len(line) >= 2:
                cv2.polylines(out, [line.round().astype(np.int32)], False, (0, 255, 0), thick, cv2.LINE_AA)

        # Draw computed center driving path in red
        if self.last_center_img is not None and len(self.last_center_img) >= 2:
            cv2.polylines(out, [self.last_center_img.round().astype(np.int32)], False,
                          (0, 0, 255), thick, cv2.LINE_AA)

        # Build text string displaying mode, lane status and offset on screen
        txt = "%s/%s  mode %s  tape:%d  lanes L:%s R:%s" % (self.bw_channel, self.tape_shade,
                                                    info["mode"], info["tape_pieces"],
                                                    "Y" if info["left_lane"] else "-",
                                                    "Y" if info["right_lane"] else "-")
        if info["offset"] is not None:
            txt += "  offset %+.1fin  heading %+.0f deg" % (info["offset_inches"], info["heading_deg"])

        # Render text overlay background box and text string
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
        cv2.putText(out, txt, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return out

    # Renders the bird's-eye debug view showing the tape mask and fitted curves
    def _draw_debug(self, bev, mask, path):
        dbg = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR) // 2
        dbg[~self.valid] = (40, 40, 40)
        dbg[mask > 0] = (255, 255, 255)

        # Draw lane lines (green) and other tape pieces (cyan) on debug image
        for r in self.rail_seen:
            if r is not None and len(r) >= 2:
                cv2.polylines(dbg, [r.round().astype(np.int32)], False, (0, 255, 0), 2)
        for o in self.objects:
            cv2.polylines(dbg, [o.round().astype(np.int32)], False, (255, 255, 0), 2)

        # Draw center path on debug image
        if path is not None:
            cv2.polylines(dbg, [path.astype(np.int32)], False, (0, 0, 255), 2)

        # Draw robot center position circle marker
        cv2.circle(dbg, tuple(self.robot.astype(int)), 5, (0, 0, 255), -1)
        self.last_debug = dbg

    # Resets internal line fitting state
    def reset(self):
        self.fits = [None, None]
        self.missed = [0, 0]
        self.objects = []
        self.used_objects = set()
        self.prev_mask = None


# Instantiates the global lane detector object
lane_detector = LaneDetector()
