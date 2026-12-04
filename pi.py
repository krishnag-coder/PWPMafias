from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
import time
from PCA9685 import PCA9685

app = Flask(__name__)

# --- NEW LANE DETECTION (GRAYSCALE + TRAPEZOID + SLOPE-INTERCEPT) ---
def detect_lanes(img):
    height, width = img.shape[:2]

    # 1. Convert to grayscale and blur (NO COLOR DETECTION)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # 2. Canny Edge Detection
    edges = cv2.Canny(blur, 50, 150)

    # 3. Trapezoid Region of Interest (ROI) Mask
    mask = np.zeros_like(edges)
    
    # Define trapezoid vertices (Bottom wide, top narrow)
    bottom_left = (int(width * 0.05), height)
    bottom_right = (int(width * 0.95), height)
    top_left = (int(width * 0.35), int(height * 0.5))
    top_right = (int(width * 0.65), int(height * 0.5))
    
    vertices = np.array([[bottom_left, top_left, top_right, bottom_right]], dtype=np.int32)
    cv2.fillPoly(mask, vertices, 255)
    
    # Apply the mask to the edges
    masked_edges = cv2.bitwise_and(edges, mask)

    # 4. Hough Transform to find line segments
    lines = cv2.HoughLinesP(
        masked_edges, 
        rho=2, 
        theta=np.pi/180, 
        threshold=30, 
        minLineLength=20, 
        maxLineGap=150
    )

    left_fit = []
    right_fit = []

    # 5. Slope-Intercept separation
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x1 == x2:
                continue # Avoid division by zero
            
            slope = (y2 - y1) / (x2 - x1)
            intercept = y1 - slope * x1

            # Categorize based on slope (ignore perfectly horizontal lines)
            if slope < -0.3: # Left lane
                left_fit.append((slope, intercept))
            elif slope > 0.3: # Right lane
                right_fit.append((slope, intercept))

    # Function to extend coordinates to the ends of the frame
    def get_line_coords(fit, y_bottom, y_top):
        if len(fit) == 0:
            return None
        
        # Average the slopes and intercepts
        fit_average = np.average(fit, axis=0)
        slope, intercept = fit_average
        
        # Calculate x coordinates for the top and bottom of the frame
        # y = m*x + b  ->  x = (y - b) / m
        try:
            x_bottom = int((y_bottom - intercept) / slope)
            x_top = int((y_top - intercept) / slope)
        except OverflowError: # Fallback for extreme vertical lines
            return None
            
        return ((x_bottom, y_bottom), (x_top, y_top))

    # We want lines to span from the very bottom to the very top of the frame
    y_bottom = height
    y_top = 0

    left_line = get_line_coords(left_fit, y_bottom, y_top)
    right_line = get_line_coords(right_fit, y_bottom, y_top)

    # 6. Draw the lines
    line_img = np.zeros_like(img)
    
    if left_line is not None:
        cv2.line(line_img, left_line[0], left_line[1], (0, 255, 0), 10)
    if right_line is not None:
        cv2.line(line_img, right_line[0], right_line[1], (0, 255, 0), 10)

    # 7. Draw the Predicted Center Line
    if left_line is not None and right_line is not None:
        # Both lanes detected
        x_bottom_center = int((left_line[0][0] + right_line[0][0]) / 2)
        x_top_center = int((left_line[1][0] + right_line[1][0]) / 2)
        cv2.line(line_img, (x_bottom_center, y_bottom), (x_top_center, y_top), (0, 0, 255), 8)
    elif left_line is not None:
        # Only left lane detected - predict center based on average lane width offset
        lane_width = int(width * 0.45) 
        x_bottom_center = left_line[0][0] + lane_width
        x_top_center = left_line[1][0] + lane_width
        cv2.line(line_img, (x_bottom_center, y_bottom), (x_top_center, y_top), (0, 0, 255), 8)
    elif right_line is not None:
        # Only right lane detected - predict center based on average lane width offset
        lane_width = int(width * 0.45)
        x_bottom_center = right_line[0][0] - lane_width
        x_top_center = right_line[1][0] - lane_width
        cv2.line(line_img, (x_bottom_center, y_bottom), (x_top_center, y_top), (0, 0, 255), 8)

    # Optional: Draw the trapezoid lightly so you can visualize the ROI on stream
    cv2.polylines(line_img, [vertices], isClosed=True, color=(255, 255, 0), thickness=1)

    # Combine original image with lines
    result = cv2.addWeighted(img, 1.0, line_img, 1.0, 0)
    return result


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

    # Speeds lowered to 25 to allow continuous camera processing time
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

        # Slower fallback payload speed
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
