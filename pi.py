from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
from PCA9685 import PCA9685

app = Flask(__name__)


# --- LANE DETECTION FUNCTIONS ---
def average_line(lines, height):
    slopes = []
    intercepts = []
    for x1, y1, x2, y2 in lines:
        if x1 != x2:
            slope = (y2 - y1) / (x2 - x1)
            if abs(slope) >= 0.4:
                slopes.append(slope)
                intercepts.append(y1 - slope * x1)

    if not slopes:
        return None

    slope = np.mean(slopes)
    intercept = np.mean(intercepts)
    top_y = int(height * 0.6)
    bottom_y = height - 1
    top_x = int((top_y - intercept) / slope)
    bottom_x = int((bottom_y - intercept) / slope)
    return (bottom_x, bottom_y), (top_x, top_y)


def detect_lanes(img):
    height, width = img.shape[:2]
    gray = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    mask = np.zeros_like(edges)
    region = np.array([[
        (0, height - 1),
        (int(width * 0.42), int(height * 0.6)),
        (int(width * 0.58), int(height * 0.6)),
        (width - 1, height - 1)
    ]], dtype=np.int32)
    cv2.fillPoly(mask, region, 255)
    edges = cv2.bitwise_and(edges, mask)

    segments = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=30,
        minLineLength=max(20, height // 20),
        maxLineGap=max(15, height // 25)
    )

    left = []
    right = []
    if segments is not None:
        for segment in segments:
            x1, y1, x2, y2 = segment[0]
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope < -0.4:
                left.append((x1, y1, x2, y2))
            elif slope > 0.4:
                right.append((x1, y1, x2, y2))

    left_line = average_line(left, height)
    right_line = average_line(right, height)

    if left_line:
        cv2.line(img, left_line[0], left_line[1], (0, 255, 0), 3)
    if right_line:
        cv2.line(img, right_line[0], right_line[1], (0, 255, 0), 3)

    if left_line and right_line:
        bottom_x = (left_line[0][0] + right_line[0][0]) // 2
        top_x = (left_line[1][0] + right_line[1][0]) // 2
        cv2.line(img, (bottom_x, height - 1), (top_x, int(height * 0.6)), (0, 0, 255), 3)

    return img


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
