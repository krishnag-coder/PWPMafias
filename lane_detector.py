# Finds the lane tape in camera frames and works out the driving path

# Imports OpenCV for computer vision, image processing, and camera capture
import cv2

# Imports NumPy for fast array and mathematical operations on image pixels
import numpy as np

from robot_config import CALIB_TILE, LANE_WIDTH_TILES, MIN_CONTRAST


# Helper function that ensures an integer is odd (required for certain morphological kernels)
def _odd(n):
    n = int(n)
    return n if n % 2 else n + 1


# Class responsible for processing camera frames, warping perspectives, and tracking lines
class LaneDetector:
    def __init__(self,
                 calib_tile=CALIB_TILE,
                 bev_size=(320, 384),        # Defines the width and height of the bird's-eye view image
                 tile_px=128,                # Defines the pixel size of one floor tile in bird's-eye view
                 lane_width_tiles=LANE_WIDTH_TILES,
                 min_contrast=MIN_CONTRAST,
                 tape_width_tiles=0.06,      # Expected tape width relative to a floor tile
                 max_path_tiles=2.5):        # Maximum forward viewing distance in tiles
        
        # Store input calibration tile points as float32 array
        self.calib = np.float32(calib_tile)
        
        # Set bird's-eye view width and height
        self.bw, self.bh = bev_size
        
        # Set tile pixel dimension
        self.tile = float(tile_px)
        
        # Compute gap between tapes in bird's-eye pixels
        self.W = lane_width_tiles * tile_px
        
        # Set allowable minimum and maximum lane width constraints
        self.W_min, self.W_max = 0.45 * tile_px, 2.0 * tile_px
        
        # Store minimum brightness contrast requirement
        self.min_contrast = min_contrast
        
        # Compute tape width in pixels
        self.tape_px = tape_width_tiles * tile_px

        # Sliding window search parameters for tracking lane lines
        self.win_h = 16             # Height of each individual search window
        self.margin = 36            # Horizontal search half-width around expected line position
        self.min_pix = 40           # Minimum tape pixels required inside a window to confirm a hit
        self.max_miss = 3           # Maximum consecutive empty windows allowed before giving up
        self.min_points = 4         # Minimum valid windows required to accept a detected line
        self.strip_h = 64           # Height of the bottom strip used to detect line starting points
        self.y_top = max(0, int(self.bh - max_path_tiles * tile_px))
        self.alpha = 0.6            # Smoothing factor for line fits (1.0 = no smoothing, lower = steadier)
        self.hold_frames = 8        # Number of frames to hold a line in memory after temporarily losing sight

        # Initialize internal state variables
        self._size = None
        self.fits = [None, None]    # Stores the fitted polynomials for [left_line, right_line]
        self.missed = [0, 0]
        self.last_info = {}
        self.last_debug = None
        self.want_debug = False

    # Sets up the perspective transform matrix to convert camera frames into a top-down bird's-eye view
    def _geometry(self, w, h):
        # Check if frame dimensions have changed; if not, skip recalculation
        if self._size == (w, h):
            return
        
        # Update cached frame dimensions
        self._size = (w, h)
        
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

        # Configures morphological kernels to filter out floor textures, grout lines, and noise
        h_ = _odd(self.tile * 0.165)
        self.hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_, h_))
        t = max(3, int(round(self.tape_px * 0.65)) | 1)
        self.thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (t, t))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.min_area = 0.5 * self.tile
        self.fits = [None, None]
        self.missed = [0, 0]

    # Generates a binary pixel mask highlighting the lane tape while suppressing floor details
    def tape_mask(self, bev):
        # Removes thin grout lines and marble patterns using morphological opening and closing operations
        pre = cv2.morphologyEx(bev, cv2.MORPH_CLOSE, self.thin_kernel)
        pre = cv2.morphologyEx(pre, cv2.MORPH_OPEN, self.thin_kernel)
        
        # Apply Gaussian blur to smooth pixel intensity transitions
        g = cv2.GaussianBlur(pre, (3, 3), 0)
        
        # Applies top-hat and black-hat filters to detect features darker or lighter than their immediate surroundings
        dark = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.hat_kernel)
        light = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.hat_kernel)
        
        # Combine dark and light feature maps into a single difference map
        diff = cv2.max(dark, light).astype(np.float32)
        diff[~self.valid] = 0

        # Dynamically calculates an adaptive contrast threshold based on current floor texture statistics
        vals = diff[self.valid_sample]
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med))) + 1.0
        thr = max(self.min_contrast, med + 4.0 * mad)
        mask = np.where(diff > thr, 255, 0).astype(np.uint8)

        # Filters out tiny speckle noise by analyzing connected component blob sizes
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_area
        keep[0] = False
        mask = np.where(keep[labels], 255, 0).astype(np.uint8)
        
        # Apply closing to fill small gaps inside the tape mask
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)

    # Identifies initial horizontal starting points for left and right tape lines near the bottom of the frame
    def _start_candidates(self, mask):
        # Extract a horizontal strip of pixels near the bottom of the mask
        strip = mask[self.bh - 1 - self.strip_h:self.bh - 1] > 0
        
        # Compute column-wise sum of pixels to create a histogram
        hist = strip.sum(axis=0).astype(np.float32)
        
        # Blur the histogram to smooth out minor peaks
        hist = cv2.blur(hist.reshape(1, -1), (7, 1)).ravel()
        
        # Determine minimum pixel threshold for a valid candidate start
        thr = max(5.0, 0.12 * self.strip_h)
        cands = {"L": [], "R": []}
        
        # Find up to 6 strongest column peaks on left and right sides
        for _ in range(6):
            x = int(np.argmax(hist))
            if hist[x] < thr:
                break
            # Categorize candidate as left or right based on robot centerline position
            cands["L" if x < self.robot[0] else "R"].append(x)
            # Clear out the neighborhood around this peak to find other separate peaks
            hist[max(0, x - self.margin):x + self.margin + 1] = 0
        return cands

    # Slides search windows progressively upward from the starting point to track a single tape line
    def _follow(self, mask, x_start):
        pts = []
        x, vel, miss = float(x_start), 0.0, 0
        y = int(self.bh - 2)
        
        # Loop upward row by row within window height steps until reaching top boundary
        while y - self.win_h >= self.y_top:
            y0 = y - self.win_h
            cx = x + vel
            
            # Check if expected window center is within valid bounds
            if not (0 <= cx < self.bw) or not self.valid[(y0 + y) // 2, int(cx)]:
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

    # Finds both left and right lane lines using detected bottom candidates and sliding windows
    def _find_lines(self, mask):
        cands = self._start_candidates(mask)
        lines = [None, None]
        
        # Iterate through left and right sides to follow tape lines
        for i, side in enumerate(("L", "R")):
            for x in sorted(cands[side], key=lambda c: abs(c - self.robot[0])):
                pts = self._follow(mask, x)
                if len(pts) >= self.min_points:
                    lines[i] = pts
                    break
                    
        # Validate that both lines are a realistic distance apart from each other
        if lines[0] is not None and lines[1] is not None:
            gap = lines[1][0, 0] - lines[0][0, 0]
            if not (self.W_min <= gap <= 1.3 * self.W_max):
                drop = 1 if len(lines[0]) >= len(lines[1]) else 0
                lines[drop] = None
        return lines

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
        return {"c": c, "top": float(pts[:, 1].min() - self.win_h / 2.0)}

    # Blends new curve fits with historical data to prevent jerky frame-to-frame movement
    def _update(self, i, new):
        if new is not None:
            old = self.fits[i]
            if old is not None:
                a = self.alpha
                # Blend old and new coefficients using alpha smoothing factor
                new = {"c": a * new["c"] + (1 - a) * old["c"],
                       "top": a * new["top"] + (1 - a) * old["top"]}
            self.fits[i] = new
            self.missed[i] = 0
        else:
            # Increment missed frame counter if line wasn't detected
            self.missed[i] += 1
            if self.missed[i] > self.hold_frames:
                self.fits[i] = None

    # Generates pixel points along a fitted curve for visualization
    def _curve_pts(self, f):
        ys = np.arange(self.bh - 2.0, f["top"], -4.0)
        return np.column_stack([np.polyval(f["c"], ys), ys])

    # Computes the center driving path halfway between the left and right lane lines
    def _center_path(self):
        L, R = self.fits
        if L is None and R is None:
            return None
            
        # Determine top boundary of the combined path
        if L is not None and R is not None:
            top = max(L["top"], R["top"])
        else:
            top = (L or R)["top"]
            
        ys = np.arange(self.bh - 2.0, top, -4.0)
        if len(ys) < 3:
            return None
            
        # If both lines are visible, average their x-coordinates
        if L is not None and R is not None:
            x = (np.polyval(L["c"], ys) + np.polyval(R["c"], ys)) / 2.0
        else:
            # If only one line is visible, offset by half the lane width
            f = L if L is not None else R
            sign = 1.0 if L is not None else -1.0
            slope = np.polyval(np.polyder(f["c"]), ys)
            x = np.polyval(f["c"], ys) + sign * (self.W / 2.0) * np.sqrt(1.0 + slope ** 2)
        return np.column_stack([x, ys])

    # Dynamically adapts the measured lane width based on currently tracked lines
    def _learn_width(self):
        L, R = self.fits
        y = self.robot[1]
        gap = np.polyval(R["c"], y) - np.polyval(L["c"], y)
        slope = (np.polyval(np.polyder(L["c"]), y) + np.polyval(np.polyder(R["c"]), y)) / 2.0
        gap /= np.sqrt(1.0 + slope ** 2)
        # Smoothly update lane width parameter with clamping bounds
        self.W = float(np.clip(0.9 * self.W + 0.1 * gap, self.W_min, self.W_max))

    # Main processing loop for incoming camera frames: detects tape, fits curves, and calculates steering info
    def process(self, frame):
        h, w = frame.shape[:2]
        
        # Initialize or update geometric transformation matrices
        self._geometry(w, h)
        
        # Convert frame to grayscale if it has color channels
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        
        # Compute median brightness fill value for warp borders
        fill = int(np.median(gray[::8, ::8]))
        
        # Warp camera frame to top-down bird's-eye view
        bev = cv2.warpPerspective(gray, self.M, (self.bw, self.bh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
                                  
        # Generate clean binary tape mask from bird's-eye view
        mask = self.tape_mask(bev)

        # Detect individual left and right lane line coordinates
        found = self._find_lines(mask)
        for i in (0, 1):
            self._update(i, self._fit(found[i]))
            
        # Learn adaptive lane width if both lines are actively tracked
        if found[0] is not None and found[1] is not None and None not in self.fits:
            self._learn_width()
            
        # Generate final smoothed center driving path
        path = self._center_path()

        # Build information dictionary summarizing lane status and metrics
        info = {"center_found": path is not None,
                "tracking": found[0] is not None or found[1] is not None,
                "offset": None, "heading_deg": None,
                "left_lane": found[0] is not None, "right_lane": found[1] is not None,
                "lane_width_tiles": round(self.W / self.tile, 2)}
                
        # Calculate lateral offset and heading angle relative to robot if path exists
        if path is not None:
            ys, xs = path[::-1, 1], path[::-1, 0]
            y_far = max(self.robot[1] - 0.5 * self.tile, float(ys[0]))
            x_near = float(np.interp(self.robot[1], ys, xs))
            x_far = float(np.interp(y_far, ys, xs))
            info["offset"] = round((x_far - self.robot[0]) / (self.W / 2.0), 3)
            info["heading_deg"] = round(float(np.degrees(
                np.arctan2(x_far - x_near, max(self.robot[1] - y_far, 1.0)))), 1)
        self.last_info = info

        # Draw overlays on output video frame
        out = self._draw(frame, path, info)
        
        # Render debug bird's-eye view if requested by debug stream clients
        if self.want_debug:
            self._draw_debug(bev, mask, path)
        return out, info

    # Transforms bird's-eye coordinates back into original camera image space
    def _to_cam(self, pts):
        pts = np.asarray(pts, np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Minv).reshape(-1, 2).round().astype(np.int32)

    # Draws detected lane lines (green) and center path (red) onto the live video frame
    def _draw(self, frame, path, info):
        out = frame.copy() if frame.ndim == 3 else cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        h, w = out.shape[:2]
        thick = max(3, w // 120)
        
        # Draw detected left and right lane fits in green
        for f in self.fits:
            if f is not None:
                cv2.polylines(out, [self._to_cam(self._curve_pts(f))], False,
                              (0, 255, 0), thick, cv2.LINE_AA)
                              
        # Draw computed center driving path in red
        if path is not None:
            cv2.polylines(out, [self._to_cam(path)], False, (0, 0, 255), thick, cv2.LINE_AA)

        # Build text string displaying lane status and offset metrics on screen
        txt = "lanes L:%s R:%s" % ("Y" if info["left_lane"] else "-",
                                   "Y" if info["right_lane"] else "-")
        if info["offset"] is not None:
            txt += "  offset %+.2f  heading %+.0f deg" % (info["offset"], info["heading_deg"])
            
        # Render text overlay background box and text string
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(out, (6, 6), (14 + tw, 14 + th), (0, 0, 0), -1)
        cv2.putText(out, txt, (10, 10 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        return out

    # Renders the bird's-eye debug view showing the tape mask and fitted curves
    def _draw_debug(self, bev, mask, path):
        dbg = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR) // 2
        dbg[~self.valid] = (40, 0, 40)
        dbg[mask > 0] = (255, 255, 255)
        
        # Draw fitted lane curves on debug image
        for f in self.fits:
            if f is not None:
                cv2.polylines(dbg, [self._curve_pts(f).astype(np.int32)], False, (0, 255, 0), 2)
                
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


# Instantiates the global lane detector object
lane_detector = LaneDetector()
