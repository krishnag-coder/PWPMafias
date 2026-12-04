from flask import Flask, jsonify, request, Response
import cv2
import numpy as np
import threading
import time
from PCA9685 import PCA9685

app = Flask(__name__)


# --- FINAL LANE DETECTION FUNCTION (STRAIGHT, CURVES, S-CURVES, 45° DIAGONALS, & SHARP 90° CORNERS) ---
def detect_lanes(img):
    height, width = img.shape[:2]

    # 1. Filter specifically for BLUE painter's tape (ignores tan floor tiles & grout)
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    lower_blue = np.array([90, 40, 30])
    upper_blue = np.array([140, 255, 220])
    mask = cv2.inRange(hsv, lower_blue, upper_blue)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # 2. Bird's-eye perspective transform
    src = np.float32([
        [width * 0.18, height * 0.63],
        [width * 0.82, height * 0.63],
        [0, height - 1],
        [width - 1, height - 1]
    ])
    dst = np.float32([
        [width * 0.20, 0],
        [width * 0.80, 0],
        [width * 0.20, height],
        [width * 0.80, height]
    ])

    M = cv2.getPerspectiveTransform(src, dst)
    Minv = cv2.getPerspectiveTransform(dst, src)
    warped = cv2.warpPerspective(mask, M, (width, height))

    # 3. Find two distinct lane peaks on bottom 40%
    histogram = np.sum(warped[int(height * 0.60):, :], axis=0)
    if histogram.max() == 0:
        return img

    hist_smooth = np.convolve(histogram, np.ones(15) / 15, mode='same')
    peak1 = int(np.argmax(hist_smooth))

    exclusion = int(width * 0.22)
    hist_second = hist_smooth.copy()
    hist_second[max(0, peak1 - exclusion):min(width, peak1 + exclusion)] = 0

    if hist_second.max() > 0:
        peak2 = int(np.argmax(hist_second))
        leftx_base, rightx_base = min(peak1, peak2), max(peak1, peak2)
    else:
        midpoint = width // 2
        leftx_base = peak1 if peak1 < midpoint else None
        rightx_base = peak1 if peak1 >= midpoint else None

    # 4. Sliding windows: stop tracing immediately if a lane exits the side edge or goes empty
    n_windows = 12
    window_height = height // n_windows
    nonzero = warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    margin = int(width * 0.14)
    minpix = 25

    def trace_lane(start_x, other_base_x=None):
        if start_x is None:
            return np.array([], dtype=int), None

        cur_x = start_x
        inds = []
        win_centers = []
        empty_streak = 0

        for window in range(n_windows):
            win_y_low = height - (window + 1) * window_height
            win_y_high = height - window * window_height
            win_y_mid = (win_y_low + win_y_high) / 2.0

            good = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                    (nonzerox >= cur_x - margin) & (nonzerox < cur_x + margin)).nonzero()[0]

            if len(good) > minpix:
                empty_streak = 0
                xs = nonzerox[good]
                cur_x = int(np.mean(xs))
                inds.append(good)
                win_centers.append((cur_x, win_y_mid, xs.max() - xs.min()))

                if cur_x <= 18 or cur_x >= width - 19:
                    break
            else:
                empty_streak += 1
                if empty_streak >= 2 and len(win_centers) >= 2:
                    break

        all_inds = np.concatenate(inds) if inds else np.array([], dtype=int)

        # Check for sharp 90° L-corner on a vertical stem
        l_corner = None
        if len(win_centers) >= 3:
            stem_xs = [c[0] for c in win_centers[:-1]]
            stem_std = np.std(stem_xs)
            top_x, top_y, top_span = win_centers[-1]

            ended_early = top_y > height * 0.18
            widened_or_jumped = (top_span > width * 0.10) or (abs(top_x - np.median(stem_xs)) > width * 0.08)

            if stem_std < 18.0 and (ended_early or widened_or_jumped):
                stem_x = float(np.median(stem_xs))
                band = ((nonzeroy >= top_y - 25) & (nonzeroy <= top_y + 25)).nonzero()[0]
                if len(band) > 0:
                    b_xs = nonzerox[band]
                    b_ys = nonzeroy[band]

                    # Exclude opposite lane's vertical stem
                    if other_base_x is not None:
                        b_mask = np.abs(b_xs - other_base_x) > 35
                        b_xs = b_xs[b_mask]
                        b_ys = b_ys[b_mask]

                    if len(b_xs) > 0:
                        left_ext = stem_x - b_xs.min()
                        right_ext = b_xs.max() - stem_x

                        if max(left_ext, right_ext) > width * 0.09:
                            if right_ext >= left_ext:
                                far_x = float(b_xs.max())
                                horiz_ys = b_ys[b_xs >= stem_x + 15]
                            else:
                                far_x = float(b_xs.min())
                                horiz_ys = b_ys[b_xs <= stem_x - 15]

                            corner_y = float(np.median(horiz_ys)) if len(horiz_ys) > 0 else float(top_y)
                            l_corner = np.array([
                                [stem_x, height - 1],
                                [stem_x, corner_y],
                                [far_x, corner_y]
                            ], dtype=np.int32)

        return all_inds, l_corner

    left_lane_inds, left_l_corner = trace_lane(leftx_base, rightx_base)
    right_lane_inds, right_l_corner = trace_lane(rightx_base, leftx_base)

    # Sync turn direction if both corners were found
    if left_l_corner is not None and right_l_corner is not None:
        left_len = abs(left_l_corner[2, 0] - left_l_corner[1, 0])
        right_len = abs(right_l_corner[2, 0] - right_l_corner[1, 0])
        if right_len > left_len:
            turning_left = right_l_corner[2, 0] < right_l_corner[1, 0]
            left_l_corner[2, 0] = 0 if turning_left else width - 1
        else:
            turning_right = left_l_corner[2, 0] > left_l_corner[1, 0]
            right_l_corner[2, 0] = width - 1 if turning_right else 0

    warp_overlay = np.zeros_like(img)
    MAX_STRAIGHT_DEVIATION = 8.0

    def fit_poly_visible(inds):
        ly, lx = nonzeroy[inds], nonzerox[inds]
        y_min = max(0, int(ly.min()))
        y_max = height - 1
        local_y = np.linspace(y_min, y_max, y_max - y_min + 1)

        fit1 = np.polyfit(ly, lx, 1)
        fit3 = np.polyfit(ly, lx, 3)
        line1_x = np.polyval(fit1, local_y)
        line3_x = np.polyval(fit3, local_y)

        is_lin = np.max(np.abs(line3_x - line1_x)) < MAX_STRAIGHT_DEVIATION
        fitx = line1_x if is_lin else line3_x
        return np.transpose(np.vstack([fitx, local_y])).astype(np.int32), fit1, fit3, is_lin

    left_poly_pts = None
    right_poly_pts = None
    left_fit_info = None
    right_fit_info = None

    # 5. Draw Left Lane
    if len(left_lane_inds) > 60:
        if left_l_corner is not None:
            left_poly_pts = left_l_corner
        else:
            left_poly_pts, f1, f3, is_lin = fit_poly_visible(left_lane_inds)
            left_fit_info = (f1, f3, is_lin)
        cv2.polylines(warp_overlay, [left_poly_pts], isClosed=False, color=(0, 255, 0), thickness=10)

    # 6. Draw Right Lane
    if len(right_lane_inds) > 60:
        if right_l_corner is not None:
            right_poly_pts = right_l_corner
        else:
            right_poly_pts, f1, f3, is_lin = fit_poly_visible(right_lane_inds)
            right_fit_info = (f1, f3, is_lin)
        cv2.polylines(warp_overlay, [right_poly_pts], isClosed=False, color=(0, 255, 0), thickness=10)

    # 7. Draw Center Lane
    if left_poly_pts is not None and right_poly_pts is not None:
        if left_l_corner is not None and right_l_corner is not None:
            center_pts = ((left_l_corner.astype(np.float32) + right_l_corner.astype(np.float32)) / 2).astype(np.int32)
        elif left_l_corner is not None or right_l_corner is not None:
            if left_l_corner is None:
                turning_left = right_l_corner[2, 0] < right_l_corner[1, 0]
                est_y = right_l_corner[1, 1] + (110 if turning_left else -110)
                l_pts = np.array([
                    [left_poly_pts[-1, 0], height - 1],
                    [left_poly_pts[-1, 0], est_y],
                    [right_l_corner[2, 0], est_y]
                ], dtype=np.int32)
                r_pts = right_l_corner
            else:
                turning_right = left_l_corner[2, 0] > left_l_corner[1, 0]
                est_y = left_l_corner[1, 1] + (110 if turning_right else -110)
                r_pts = np.array([
                    [right_poly_pts[-1, 0], height - 1],
                    [right_poly_pts[-1, 0], est_y],
                    [left_l_corner[2, 0], est_y]
                ], dtype=np.int32)
                l_pts = left_l_corner
            center_pts = ((l_pts.astype(np.float32) + r_pts.astype(np.float32)) / 2).astype(np.int32)
        else:
            lane_width_bottom = float(right_poly_pts[-1, 0] - left_poly_pts[-1, 0])
            full_y = np.linspace(0, height - 1, height)

            def eval_extended(pts, fit_info):
                y_top = int(pts[0, 1])
                if y_top == 0 or fit_info is None:
                    return np.interp(full_y, pts[:, 1], pts[:, 0])
                f1, f3, is_lin = fit_info
                return np.polyval(f1, full_y) if is_lin else np.polyval(f3, full_y)

            lx_full = eval_extended(left_poly_pts, left_fit_info)
            rx_full = eval_extended(right_poly_pts, right_fit_info)

            if left_poly_pts[0, 1] < right_poly_pts[0, 1] - 40:
                center_x = lx_full + (lane_width_bottom / 2.0)
            elif right_poly_pts[0, 1] < left_poly_pts[0, 1] - 40:
                center_x = rx_full - (lane_width_bottom / 2.0)
            else:
                center_x = (lx_full + rx_full) / 2.0

            center_pts = np.column_stack([center_x, full_y]).astype(np.int32)

        cv2.polylines(warp_overlay, [center_pts], isClosed=False, color=(0, 0, 255), thickness=8)

    # 8. Unwarp overlay back onto camera frame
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
