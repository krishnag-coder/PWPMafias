from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
import time
import math
from PCA9685 import PCA9685

app = Flask(__name__)

# --- STABILIZED LANE DETECTION (WEIGHTED POINT-SLOPE FORM) ---
def detect_lanes(img):
    height, width = img.shape[:2]

    # 1. Grayscale and Blur
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Canny Edge Detection (Detects ALL sharp edges)
    edges = cv2.Canny(blur, 50, 150)

    # 3. Trapezoid Region of Interest (ROI)
    mask = np.zeros_like(edges)
    bottom_left = (int(width * 0.05), height)
    bottom_right = (int(width * 0.95), height)
    top_left = (int(width * 0.35), int(height * 0.5))
    top_right = (int(width * 0.65), int(height * 0.5))
    
    vertices = np.array([[bottom_left, top_left, top_right, bottom_right]], dtype=np.int32)
    cv2.fillPoly(mask, vertices, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    # 4. Hough Transform (Tuned for cleaner tape edges)
    lines = cv2.HoughLinesP(
        masked_edges, 
        rho=2, 
        theta=np.pi/180, 
        threshold=40, 
        minLineLength=40,  # Increased to ignore tiny specs of noise
        maxLineGap=50      # Decreased to prevent jumping across gaps to noise
    )

    # Variables for weighted averages
    left_lines_data = []  # Store (slope, midpoint_x, midpoint_y, length)
    right_lines_data = []

    y_bottom = height
    y_top = int(height * 0.55) # Draw up to the horizon

    line_img = np.zeros_like(img)

    # 5. Extract Point-Slope Data for ALL lines
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            if x1 == x2: # Prevent division by zero
                continue
            
            # Draw ALL detected raw edges in Cyan so you can see what the robot sees
            cv2.line(line_img, (x1, y1), (x2, y2), (255, 255, 0), 2)
            
            # Calculate length, slope (m), and midpoint (x, y)
            length = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            m = (y2 - y1) / (x2 - x1)
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2

            # Ignore extremely flat noise
            if -0.3 < m < 0.3:
                continue

            # Sort into left or right lane based on slope
            if m < -0.3: 
                left_lines_data.append((m, mid_x, mid_y, length))
            elif m > 0.3: 
                right_lines_data.append((m, mid_x, mid_y, length))

    # Helper function to process weighted point-slope math
    def get_weighted_line(lane_data):
        if len(lane_data) == 0:
            return None
        
        # Calculate weighted averages based on line length
        total_weight = sum(item[3] for item in lane_data)
        avg_m = sum(item[0] * item[3] for item in lane_data) / total_weight
        avg_x = sum(item[1] * item[3] for item in lane_data) / total_weight
        avg_y = sum(item[2] * item[3] for item in lane_data) / total_weight
        
        # Extrapolate using the rearranged Point-Slope formula: x = ((y - y1) / m) + x1
        try:
            x_bottom = int(((y_bottom - avg_y) / avg_m) + avg_x)
            x_top = int(((y_top - avg_y) / avg_m) + avg_x)
            return (x_bottom, y_bottom, x_top, y_top)
        except Exception:
            return None

    # 6. Generate the final stabilized lines
    left_lane = get_weighted_line(left_lines_data)
    right_lane = get_weighted_line(right_lines_data)

    left_line_drawn = False
    right_line_drawn = False

    if left_lane:
        cv2.line(line_img, (left_lane[0], left_lane[1]), (left_lane[2], left_lane[3]), (0, 255, 0), 10)
        left_line_drawn = True

    if right_lane:
        cv2.line(line_img, (right_lane[0], right_lane[1]), (right_lane[2], right_lane[3]), (0, 255, 0), 10)
        right_line_drawn = True

    # 7. Predict the Center Line based on the stabilized edges
    if left_line_drawn and right_line_drawn:
        x_bottom_center = int((left_lane[0] + right_lane[0]) / 2)
        x_top_center = int((left_lane[2] + right_lane[2]) / 2)
        cv2.line(line_img, (x_bottom_center, y_bottom), (x_top_center, y_top), (0, 0, 255), 8)
        
    elif left_line_drawn:
        lane_width = int(width * 0.45) 
        cv2.line(line_img, (left_lane[0] + lane_width, y_bottom), (left_lane[2] + lane_width, y_top), (0, 0, 255), 8)
        
    elif right_line_drawn:
        lane_width = int(width * 0.45)
        cv2.line(line_img, (right_lane[0] - lane_width, y_bottom), (right_lane[2] - lane_width, y_top), (0, 0, 255), 8)

    # Optional: Draw the trapezoid lightly so you can verify what the camera is focusing on
    cv2.polylines(line_img, [vertices], isClosed=True, color=(100, 100, 100), thickness=2)

    # Overlay everything onto the original frame
    return cv2.addWeighted(img, 0.8, line_img, 1.0, 0)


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
            time.sleep(0.01)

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

    def move_forward(self, speed=25):
        print(f"Moving Forward at speed {speed}")
        self.pwm.setDutycycle(self.PWMA, speed + 5)
        self.pwm.setLevel(self.AIN1, 0)
        self.pwm.setLevel(self.AIN2, 1)
        self.pwm.setDutycycle(self.PWMB, speed)
        self.pwm.setLevel(self.BIN1, 0)
        self.pwm.setLevel(self.BIN2, 1)

    def move_backward(self, speed=25):
        print(f"Moving Backward at speed {speed}")
        self.pwm.setDutycycle(self.PWMA, speed)
        self.pwm.setLevel(self.AIN1, 1)
        self.pwm.setLevel(self.AIN2, 0)
        self.pwm.setDutycycle(self.PWMB, speed + 7)
        self.pwm.setLevel(self.BIN1, 1)
        self.pwm.setLevel(self.BIN2, 0)

    def turn(self, direction, speed=25):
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

        speed = payload.get("speed", 25)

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
