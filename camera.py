# Reads the camera and runs lane detection in background threads

# Imports OpenCV for computer vision, image processing, and camera capture
import cv2

# Imports threading utilities to handle background camera capturing and processing
import threading

# Imports time functions for tracking FPS and delays
import time

from robot_config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
from video_stream import FrameChannel, _encode
from lane_detector import lane_detector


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
