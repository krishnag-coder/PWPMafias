# The robot control buttons: up, down, left, right, pause and play

from flask import Blueprint, jsonify

from web_config import SPEED
from pi_api import forward_to_pi
from user_log import write_log

controls_bp = Blueprint("controls", __name__)


# Sends the command to the Pi, logs it to the .txt file, and builds the JSON reply
# The reply includes "log_line" so the page can display what was saved
def run_action(action, payload, extra=None):
    pi_status = forward_to_pi(action, data_payload=payload)
    log_line = write_log(action, pi_status)
    body = {"method": action, "pi_response": pi_status, "log_line": log_line}
    if extra:
        body.update(extra)
    return jsonify(body)


@controls_bp.route("/up", methods=["POST"])
def up():
    print("Action triggered: up")
    return run_action("up", {"speed": SPEED, "duration": 2.0})


@controls_bp.route("/down", methods=["POST"])
def down():
    print("Action triggered: down")
    return run_action("down", {"speed": SPEED, "duration": 2.0})


@controls_bp.route("/right", methods=["POST"])
def right():
    print("Action triggered: right")
    return run_action("right", {"speed": SPEED, "duration": 1.5})


@controls_bp.route("/left", methods=["POST"])
def left():
    print("Action triggered: left")
    return run_action("left", {"speed": SPEED, "duration": 1.5})


@controls_bp.route("/pause", methods=["POST"])
def stop():
    print("Action triggered: pause")
    return run_action("pause", {})
@controls_bp.route("/stop_silent", methods=["POST"])
def stop_silent():
    # Stops the Pi motors without writing to the user actions text log
    pi_status = forward_to_pi("pause", data_payload={})
    return jsonify({"status": "ok", "pi_response": pi_status})
# Handles requests to toggle the device's power or play state
@controls_bp.route("/play", methods=["POST"])
def play():
    print("Action triggered: play (power toggle)")
    # Sends the play command and logs the result
    return run_action("play", {}, extra={"status_code": 200, "connection": "healthy"})
