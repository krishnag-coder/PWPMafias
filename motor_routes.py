# Web addresses for movement commands and motor trim

from flask import Blueprint, jsonify, request

from motors import robot

motor_bp = Blueprint("motor", __name__)

# Flask route for executing movement and power commands via HTTP POST
@motor_bp.route("/action/<command>", methods=["POST"])
def handle_action(command):
    payload = request.get_json(silent=True) or {}
    result = robot.execute(command, payload)
    if isinstance(result, tuple):
        response, status_code = result
        return jsonify(response), status_code
    return jsonify(result)

# Flask route for getting or setting motor drift trim values
@motor_bp.route("/trim", methods=["GET", "POST"])
def trim():
    data = request.get_json(silent=True) or {}
    fwd = data.get("forward", request.args.get("forward"))
    bwd = data.get("backward", request.args.get("backward"))
    if fwd is not None or bwd is not None:
        robot.set_trim(None if fwd is None else float(fwd),
                       None if bwd is None else float(bwd))
    return jsonify(robot.trim)
