import cv2
import threading
import time

from robot_config import CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_FPS
from video_stream import FrameChannel, _encode
from lane_detector import lane_detector


class VideoCamera:
    def __init__(self, detector, index=0):
        self.detector = detector
        
        # Use V4L2 backend explicitly on Linux/Pi for lower overhead
        self.video = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not self.video.isOpened():
            self.video = cv2.VideoCapture(index)

        # Set MJPG BEFORE resolution/FPS to prevent slow uncompressed YUYV fallback
        self.video.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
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

        # Capture -> Detection synchronization
        self._frame = None
        self._frame_id = 0
        self._new_frame = threading.Condition()

        # Detection -> Encoding synchronization (decouples slow JPEG encoding)
        self._encode_cond = threading.Condition()
        self._encode_id = 0
        self._pending_lanes = None
        self._pending_debug = None

        self.running = True

        # Start 3 separate workers: Capture, Detection, and Stream Encoding
        for target in (self._capture_loop, self._detect_loop, self._encode_loop):
            threading.Thread(target=target, daemon=True).start()

    def stop(self):
        self.running = False
        with self._new_frame:
            self._new_frame.notify_all()
        with self._encode_cond:
            self._encode_cond.notify_all()
        if self.video.isOpened():
            self.video.release()

    def _capture_loop(self):
        while self.running:
            if not self.video.isOpened():
                time.sleep(0.05)
                continue

            ok, frame = self.video.read()
            if not ok or frame is None:
                time.sleep(0.01)
                continue

            with self._new_frame:
                self._frame = frame
                self._frame_id += 1
                self._new_frame.notify_all()

    def _detect_loop(self):
        last_id = -1
        t_prev = time.monotonic()

        while self.running:
            with self._new_frame:
                self._new_frame.wait_for(
                    lambda: not self.running or self._frame_id != last_id,
                    timeout=0.5,
                )
                if not self.running:
                    break
                if self._frame is None or self._frame_id == last_id:
                    continue
                frame, last_id = self._frame, self._frame_id

            want_debug = self.debug.wanted()
            self.detector.want_debug = want_debug

            try:
                annotated, info = self.detector.process(frame)
            except Exception as exc:
                print("lane detection error:", exc)
                self.detector.reset()
                continue

            now = time.monotonic()
            dt = max(1e-4, now - t_prev)
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
            t_prev = now

            updated_info = dict(info, fps=round(self.fps, 1))
            with self.info_lock:
                self.info = updated_info

            # Hand off frames to the encoder thread without blocking detection
            if self.lanes.wanted() or (want_debug and self.detector.last_debug is not None):
                with self._encode_cond:
                    self._pending_lanes = annotated if self.lanes.wanted() else None
                    self._pending_debug = (
                        self.detector.last_debug
                        if (want_debug and self.detector.last_debug is not None)
                        else None
                    )
                    self._encode_id += 1
                    self._encode_cond.notify()

    def _encode_loop(self):
        last_raw_id = -1
        last_proc_id = -1

        while self.running:
            # 1. Encode raw feed if watched and a new frame arrived
            if self.raw.wanted():
                with self._new_frame:
                    raw_frame = self._frame if self._frame_id != last_raw_id else None
                    if raw_frame is not None:
                        last_raw_id = self._frame_id
                if raw_frame is not None:
                    self.raw.publish(_encode(raw_frame))

            # 2. Encode annotated/debug feeds if watched
            with self._encode_cond:
                self._encode_cond.wait_for(
                    lambda: not self.running or self._encode_id != last_proc_id,
                    timeout=0.05,
                )
                if not self.running:
                    break
                if self._encode_id != last_proc_id:
                    lanes_img = self._pending_lanes
                    debug_img = self._pending_debug
                    self._pending_lanes = None
                    self._pending_debug = None
                    last_proc_id = self._encode_id
                else:
                    lanes_img = debug_img = None

            if lanes_img is not None and self.lanes.wanted():
                self.lanes.publish(_encode(lanes_img))
            if debug_img is not None and self.debug.wanted():
                self.debug.publish(_encode(debug_img))

    def latest_frame(self):
        with self._new_frame:
            return None if self._frame is None else self._frame.copy()

    def lane_info(self):
        with self.info_lock:
            return dict(self.info)


pi_camera = VideoCamera(lane_detector)
