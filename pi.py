from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
from PCA9685 import PCA9685

app = Flask(__name__)


# --- LANE DETECTION FUNCTION (SUPPORTS STRAIGHT, CURVES, & S-CURVES) ---
def detect_lanes(img):
    height, width = img.shape[:2]

    # 1. Edge / lane pixel detection
    gray = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # 2. Bird's-eye perspective transform (adjust src points if camera angle changes)
    src = np.float32([
        [width * 0.40, height * 0.60],  # Top-left of road trapezoid
        [width * 0.60, height * 0.60],  # Top-right of road trapezoid
        [width * 0.05, height - 1],     # Bottom-left
        [width * 0.95, height - 1]      # Bottom-right
    ])
    dst = np.float32([
        [width * 0.25, 0],
        [width * 0.75, 0],
        [width * 0.25, height],
        [width * 0.75, height]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    warped = cv2.warpPerspective(edges, M, (width, height))

    # 3. Histogram on bottom half to find left & right lane starting X positions
    histogram = np.sum(warped[height // 2:, :], axis=0)
    midpoint = width // 2
    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    # 4. Sliding windows to trace curves & S-curves upward
    n_windows = 9
    window_height = height // n_windows
    nonzero = warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base
    margin = int(width * 0.12)   # Search width around each window
    minpix = 25                  # Min pixels to recenter window

    left_lane_inds = []
    right_lane_inds = []

    for window in range(n_windows):
        win_y_low = height - (window + 1) * window_height
        win_y_high = height - window * window_height

        win_xleft_low = leftx_current - margin
        win_xleft_high = leftx_current + margin
        win_xright_low = rightx_current - margin
        win_xright_high = rightx_current + margin

        good_left = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                     (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
        good_right = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                      (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

        left_lane_inds.append(good_left)
        right_lane_inds.append(good_right)

        # Shift window center to follow the curve
        if len(good_left) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left]))
        if len(good_right) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right]))

    left_lane_inds = np.concatenate(left_lane_inds)
    right_lane_inds = np.concatenate(right_lane_inds)

    # Create blank overlay in bird's-eye space
    warp_overlay = np.zeros_like(img)
    ploty = np.linspace(0, height - 1, height)

    left_fitx = None
    right_fitx = None

    # 5. Fit 2nd-degree polynomials (handles straight lines, curves, and S-curves)
    if len(left_lane_inds) > 50:
        left_fit = np.polyfit(nonzeroy[left_lane_inds], nonzerox[left_lane_inds], 2)
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(warp_overlay, pts_left, isClosed=False, color=(0, 255, 0), thickness=8)

    if len(right_lane_inds) > 50:
        right_fit = np.polyfit(nonzeroy[right_lane_inds], nonzerox[right_lane_inds], 2)
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]
        pts_right = np.array([np.transpose(np.vstack([right_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(warp_overlay, pts_right, isClosed=False, color=(0, 255, 0), thickness=8)

    # 6. Draw curved red center lane when both lanes are found
    if left_fitx is not None and right_fitx is not None:
        center_fitx = (left_fitx + right_fitx) / 2
        pts_center = np.array([np.transpose(np.vstack([center_fitx, ploty]))], dtype=np.int32)
        cv2.polylines(warp_overlay, pts_center, isClosed=False, color=(0, 0, 255), thickness=6)

    # 7. Unwarp the overlay back onto the original camera perspective
    unwarped_overlay = cv2.warpPerspective(warp_overlay, Minv, (width, height))
    return cv2.addWeighted(img, 1.0, unwarped_overlay, 1.0, 0)


# --- CAMERA STREAMING ---
class VideoCamera:
    def __init__(self):
        self.video = cv2.VideoCapture(0)
        self.grabbed, self.frame = self.video.read()
        self.running = True
        self.lock = threading.Lock()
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

    def get_raw_frame(self):
        with self.lock:
            if not self.grabbed or self.frame is None:
                return None
            frame_copy = self.frame.copy()
        ret, jpeg = cv2.imencode('.jpg', frame_copy)
        return jpeg.tobytes()

    def get_lane_frame(self):
        with self.lock:
            if not self.grabbed or self.frame is None:
                return None
            frame_copy = self.frame.copy()
        processed = detect_lanes(frame_copy)
        ret, jpeg = cv2.imencode('.jpg', processed)
        return jpeg.tobytes()


pi_camera = VideoCamera()


def gen_frames(frame_provider):
    while True:
        frame = frame_provider()
        if frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


@app.route('/video_feed_lanes')
def video_feed_lanes():
    return Response(gen_frames(pi_camera.get_lane_frame),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/video_feed_raw')
def video_feed_raw():
    return Response(gen_frames(pi_camera.get_raw_frame),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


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
    payload = request.get_json() or {}
    result = robot.execute(command, payload)
    if isinstance(result, tuple):
        response, status_code = result
        return jsonify(response), status_code
    return jsonify(result)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, threaded=True)
