# Encodes frames as JPEG and shares the newest one with everyone watching

# Imports OpenCV for computer vision, image processing, and camera capture
import cv2

# Imports threading utilities to handle background camera capturing and processing
import threading

# Imports time functions for tracking FPS and delays
import time

from robot_config import JPEG_QUALITY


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
