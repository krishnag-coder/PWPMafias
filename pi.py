# Imports the Flask web framework to create the server and handle HTTP requests
from flask import Flask, jsonify, request, Response

# Imports OpenCV for computer vision, image processing, and camera capture
import cv2

# Imports NumPy for fast array and mathematical operations on image pixels
import numpy as np

# Imports threading utilities to handle background camera capturing and processing
import threading

# Imports time functions for tracking FPS and delays
import time

# Imports JSON for parsing and saving data files
import json

# Imports OS utilities for file and directory path management
import os

# Imports the hardware driver class for the PCA9685 PWM motor controller board
from PCA9685 import PCA9685

# Initializes the Flask application instance
app = Flask(__name__)

# Defines the default width of the camera video stream in pixels
CAMERA_WIDTH = 640

# Defines the default height of the camera video stream in pixels
CAMERA_HEIGHT = 480

# Sets the target frames per second for the camera capture
CAMERA_FPS = 30

# Sets the compression quality (1-100) for streaming JPEG video frames over HTTP
JPEG_QUALITY = 70

# Defines the default 4 corner points of a single floor tile in the camera view
# Stored as fractions (0.0 to 1.0) of the image width and height:
# Order: top-left, top-right, bottom-right, bottom-left
CALIB_TILE = [(0.251, 0.319), (0.791, 0.319), (0.859, 0.707), (0.164, 0.707)]

# Sets the file path where camera calibration coordinates are loaded from locally
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")

# Attempts to load saved calibration coordinates from calib.json if it exists
try:
    with open(CALIB_FILE) as _f:
        CALIB_TILE = [tuple(p) for p in json.load(_f)["tile"]]
    print("Loaded camera calibration from", CALIB_FILE)
except (OSError, ValueError, KeyError):
    pass

# Defines the gap distance between the two lane tapes in floor tiles
LANE_WIDTH_TILES = 1.0

# Sets the minimum brightness contrast required to distinguish tape from the floor
MIN_CONTRAST = 16

# Defines default motor speed offsets to prevent the robot from drifting sideways
MOTOR_TRIM = {"forward": 0, "backward": 0}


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


# Manages thread-safe distribution of latest JPEG video frames to streaming clients
class FrameChannel:
    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg = None
        self.seq = 0
        self.last_request = 0.0

    # Publishes a newly encoded JPEG frame and notifies waiting client threads
    def publish(self, jpeg):
        with self.cond:
            self.jpeg = jpeg
            self.seq += 1
            # Wake up all client threads waiting for a new frame
            self.cond.notify_all()

    # Checks if any client has requested this stream recently to save CPU cycles
    def wanted(self):
        return time.time() - self.last_request < 2.0

    # Generator function that streams MJPEG video frames over HTTP
    def stream(self):
        last = -1
        while True:
            with self.cond:
                self.last_request = time.time()
                # Wait until a fresh frame is published or timeout occurs
                self.cond.wait_for(lambda: self.jpeg is not None and self.seq != last,
                                   timeout=1.0)
                if self.seq == last or self.jpeg is None:
                    continue
                last, jpeg = self.seq, self.jpeg
            # Yield formatted MJPEG chunk to client response stream
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')


# Helper function that encodes OpenCV image frames into JPEG binary format
def _encode(img):
    ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return buf.tobytes() if ok else None


# Manages background camera capture and lane detection worker threads
class VideoCamera:
    def __init__(self, detector, index=0):
        self.detector = detector
        # Initialize OpenCV VideoCapture device
        self.video = cv2.VideoCapture(index)
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        self.video.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        self.video.set(cv2.CAP_PROP_BUFFERSIZE, 1)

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
        
        # Starts background threads for frame capture and lane detection processing
        for target in (self._capture_loop, self._detect_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()

    # Stops the camera feed and background threads
    def stop(self):
        self.running = False
        if self.video.isOpened():
            self.video.release()

    # Background thread that continuously reads frames from the camera hardware
    def _capture_loop(self):
        while self.running:
            ok, frame = self.video.read() if self.video.isOpened() else (False, None)
            if not ok or frame is None:
                time.sleep(0.05)
                continue
            with self._new_frame:
                self._frame = frame
                self._frame_id += 1
                # Notify detection loop that a new frame is ready
                self._new_frame.notify_all()
            if self.raw.wanted():
                # Publish raw camera frame to stream channel if requested
                self.raw.publish(_encode(frame))

    # Background thread that processes the latest captured frame through lane detection
    def _detect_loop(self):
        last_id = -1
        t_prev = time.time()
        while self.running:
            with self._new_frame:
                # Wait for a new un-processed frame ID
                self._new_frame.wait_for(
                    lambda: self._frame is not None and self._frame_id != last_id, timeout=1.0)
                if self._frame is None or self._frame_id == last_id:
                    continue
                frame, last_id = self._frame, self._frame_id

            # Check if debug stream is being watched to toggle debug generation
            self.detector.want_debug = self.debug.wanted()
            try:
                # Run core lane detector process on current frame
                annotated, info = self.detector.process(frame)
            except Exception as exc:
                print("lane detection error:", exc)
                self.detector.reset()
                continue

            # Calculate and smooth processing frames-per-second (FPS)
            now = time.time()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(1e-3, now - t_prev))
            t_prev = now
            info = dict(info, fps=round(self.fps, 1))
            
            # Thread-safely update global status info dictionary
            with self.info_lock:
                self.info = info

            # Publish annotated lane view and debug view if requested
            if self.lanes.wanted():
                self.lanes.publish(_encode(annotated))
            if self.detector.want_debug and self.detector.last_debug is not None:
                self.debug.publish(_encode(self.detector.last_debug))

    # Returns a copy of the most recent camera frame
    def latest_frame(self):
        with self._new_frame:
            return None if self._frame is None else self._frame.copy()

    # Returns the latest lane detection status dictionary
    def lane_info(self):
        with self.info_lock:
            return dict(self.info)


# Instantiates the global video camera manager
pi_camera = VideoCamera(lane_detector)

# Defines the MJPEG streaming HTTP content type boundary
STREAM = 'multipart/x-mixed-replace; boundary=frame'

# Flask route for streaming annotated lane detection video feed
@app.route('/video_feed_lanes')
def video_feed_lanes():
    return Response(pi_camera.lanes.stream(), mimetype=STREAM)

# Flask route for streaming raw camera video feed
@app.route('/video_feed_raw')
def video_feed_raw():
    return Response(pi_camera.raw.stream(), mimetype=STREAM)

# Flask route for streaming bird's-eye debug visualization
@app.route('/video_feed_debug')
def video_feed_debug():
    return Response(pi_camera.debug.stream(), mimetype=STREAM)

# Flask route returning current lane status metrics as JSON
@app.route('/lane_status')
def lane_status():
    return jsonify(pi_camera.lane_info())

# Flask route providing a single camera snapshot image
@app.route("/snapshot")
def snapshot():
    frame = pi_camera.latest_frame()
    if frame is None:
        return "no camera frame yet", 503
    return Response(_encode(frame), mimetype="image/jpeg")


# Class managing motor control signals, power states, and motion commands via PCA9685
class Robot:
    def __init__(self):
        # PCA9685 channel pin mappings for motor drivers A and B
        self.PWMA = 0
        self.AIN1 = 2
        self.AIN2 = 1
        self.PWMB = 5
        self.BIN1 = 3
        self.BIN2 = 4

        # Initializes the PWM driver controller at I2C address 0x40
        self.pwm = PCA9685(0x40, debug=False)
        self.pwm.setPWMFreq(50)
        self.powered_on = False
        self.trim = dict(MOTOR_TRIM)
        self.motion = None

    # Helper function clamping motor speed values between 0 and 100
    @staticmethod
    def _clamp(v):
        return int(max(0, min(100, round(v))))

    # Sends low-level PWM duty cycles and direction levels to both motors
    def _drive(self, speed_a, speed_b, a_forward, b_forward):
        # Set motor A PWM duty cycle and directional GPIO pins
        self.pwm.setDutycycle(self.PWMA, self._clamp(speed_a))
        self.pwm.setLevel(self.AIN1, 0 if a_forward else 1)
        self.pwm.setLevel(self.AIN2, 1 if a_forward else 0)
        
        # Set motor B PWM duty cycle and directional GPIO pins
        self.pwm.setDutycycle(self.PWMB, self._clamp(speed_b))
        self.pwm.setLevel(self.BIN1, 0 if b_forward else 1)
        self.pwm.setLevel(self.BIN2, 1 if b_forward else 0)

    # Immediately halts all motor movement
    def stop_motors(self):
        self.motion = None
        # Zero out duty cycles and reset pins for both motors
        self.pwm.setDutycycle(self.PWMA, 0)
        self.pwm.setLevel(self.AIN1, 0)
        self.pwm.setLevel(self.AIN2, 0)
        self.pwm.setDutycycle(self.PWMB, 0)
        self.pwm.setLevel(self.BIN1, 0)
        self.pwm.setLevel(self.BIN2, 0)

    # Toggles the robot's overall power state on or off
    def toggle_power(self):
        self.powered_on = not self.powered_on
        if not self.powered_on:
            self.stop_motors()
        print(f"-> Robot Power System: {'ON' if self.powered_on else 'OFF'}")
        return self.powered_on

    # Commands the robot to move forward, applying motor trim adjustments
    def move_forward(self, speed=45):
        # Compute speed adjustment from forward drift trim settings
        t = self.trim["forward"] / 2.0
        print(f"Moving Forward at speed {speed} (trim {self.trim['forward']:+})")
        # Drive both motors forward with applied trim differences
        self._drive(speed + t, speed - t, True, True)
        self.motion = ("up", speed)

    # Commands the robot to move backward, applying motor trim adjustments
    def move_backward(self, speed=45):
        # Compute speed adjustment from backward drift trim settings
        t = self.trim["backward"] / 2.0
        print(f"Moving Backward at speed {speed} (trim {self.trim['backward']:+})")
        # Drive both motors backward with applied trim differences
        self._drive(speed + t, speed - t, False, False)
        self.motion = ("down", speed)

    # Commands the robot to turn left or right in place
    def turn(self, direction, speed=45):
        if direction == "right":
            print(f"Turning Right at speed {speed}")
            # Spin motor A forward and motor B backward for right pivot turn
            self._drive(speed, speed, True, False)
        elif direction == "left":
            print(f"Turning Left at speed {speed}")
            # Spin motor A backward and motor B forward for left pivot turn
            self._drive(speed, speed, False, True)
        else:
            raise ValueError("Direction must be 'left' or 'right'")
        self.motion = (direction, speed)

    # Updates forward/backward motor drift trim values live
    def set_trim(self, forward=None, backward=None):
        if forward is not None:
            self.trim["forward"] = float(max(-30, min(30, forward)))
        if backward is not None:
            self.trim["backward"] = float(max(-30, min(30, backward)))
            
        # Re-apply current active motion command immediately with updated trim values
        if self.motion and self.motion[0] == "up":
            self.move_forward(self.motion[1])
        elif self.motion and self.motion[0] == "down":
            self.move_backward(self.motion[1])
        return dict(self.trim)

    # Executes high-level movement and power commands received from API requests
    def execute(self, command, payload=None):
        payload = payload or {}

        # Handle power toggle command
        if command == "play":
            return {
                "status": "executed",
                "robot_powered_on": self.toggle_power()
            }

        # Reject movement commands if robot power system is turned off
        if not self.powered_on and command in ["up", "down", "left", "right"]:
            return {
                "status": "ignored",
                "reason": "Robot system is off. Use 'play' to turn on."
            }, 400

        # Extract movement speed parameter from request payload
        speed = payload.get("speed", 50)

        # Route directional commands to corresponding robot methods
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


# Instantiates the global robot controller object
robot = Robot()

# Flask route for executing movement and power commands via HTTP POST
@app.route("/action/<command>", methods=["POST"])
def handle_action(command):
    payload = request.get_json(silent=True) or {}
    result = robot.execute(command, payload)
    if isinstance(result, tuple):
        response, status_code = result
        return jsonify(response), status_code
    return jsonify(result)

# Flask route for getting or setting motor drift trim values
@app.route("/trim", methods=["GET", "POST"])
def trim():
    data = request.get_json(silent=True) or {}
    fwd = data.get("forward", request.args.get("forward"))
    bwd = data.get("backward", request.args.get("backward"))
    if fwd is not None or bwd is not None:
        robot.set_trim(None if fwd is None else float(fwd),
                       None if bwd is None else float(bwd))
    return jsonify(robot.trim)


# Runs the Flask web application server when the script is executed directly
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)