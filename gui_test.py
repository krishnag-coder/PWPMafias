from flask import Flask, jsonify, request
import time
from PCA9685 import PCA9685  # Imported directly from your folder!

app = Flask(__name__)

# Waveshare pin assignment configurations from your test.py
PWMA = 0
AIN1 = 2
AIN2 = 1
PWMB = 5
BIN1 = 3
BIN2 = 4

# Initialize PCA9685 at I2C address 0x40
pwm = PCA9685(0x40, debug=False)
pwm.setPWMFreq(50)

# Global tracking variable
robot_powered_on = False

def stop_motors():
    """Cuts all power to the driver pins instantly"""
    pwm.setDutycycle(PWMA, 0)
    pwm.setLevel(AIN1, 0)
   pwm.setLevel(AIN2, 0)
    pwm.setDutycycle(PWMB, 0)
    pwm.setLevel(BIN1, 0)
    pwm.setLevel(BIN2, 0)

@app.route("/action/<command>", methods=["POST"])
def handle_action(command):
    global robot_powered_on
    payload = request.get_json() or {}
    
    # 1. Master System Toggle
    if command == "play":
        robot_powered_on = not robot_powered_on
        if not robot_powered_on:
            stop_motors()
        print(f"-> Robot Power System: {'ON' if robot_powered_on else 'OFF'}")
        return jsonify({"status": "executed", "robot_powered_on": robot_powered_on})

    # 2. Block instructions if system is off
    if not robot_powered_on and command in ["up", "down", "left", "right"]:
        return jsonify({"status": "ignored", "reason": "Robot system is off. Use 'play' to turn on."}), 400

    # Extract speed safely (defaulting to 50 if missing)
    speed = payload.get("speed", 50)

    # 3. Direct Motor Drive Controls
 if command == "up":
        print(f"Moving Forward at speed {speed}")
        # Left Motor Forward
        pwm.setDutycycle(PWMA, speed+5)
        pwm.setLevel(AIN1, 0)
        pwm.setLevel(AIN2, 1)
        # Right Motor Forward
        pwm.setDutycycle(PWMB, speed)
        pwm.setLevel(BIN1, 0)
        pwm.setLevel(BIN2, 1)

    elif command == "down":
        print(f"Moving Backward at speed {speed}")
        # Left Motor Backward
        pwm.setDutycycle(PWMA, speed)
        pwm.setLevel(AIN1, 1)
        pwm.setLevel(AIN2, 0)
        # Right Motor Backward
        pwm.setDutycycle(PWMB, speed+7)
        pwm.setLevel(BIN1, 1)
        pwm.setLevel(BIN2, 0)

    elif command == "right":
        print(f"Turning Right at speed {speed}")
        # Left Motor Forward, Right Motor Backward
        pwm.setDutycycle(PWMA, speed)
        pwm.setLevel(AIN1, 0)
        pwm.setLevel(AIN2, 1)
        pwm.setDutycycle(PWMB, speed)
        pwm.setLevel(BIN1, 1)
        pwm.setLevel(BIN2, 0)

    elif command == "left":
        print(f"Turning Left at speed {speed}")
        # Left Motor Backward, Right Motor Forward
        pwm.setDutycycle(PWMA, speed)
        pwm.setLevel(AIN1, 1)
        pwm.setLevel(AIN2, 0)
        pwm.setDutycycle(PWMB, speed)
        pwm.setLevel(BIN1, 0)
        pwm.setLevel(BIN2, 1)

    elif command == "pause":
        print("Executing Emergency Stop")
        stop_motors()

    return jsonify({"status": "executed", "command": command, "robot_powered_on": robot_powered_on})
if __name__ == "__main__":
    # Launch server so it's accessible across your network mesh
    app.run(host="0.0.0.0", port=5001)

