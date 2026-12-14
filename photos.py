# Saves the robot's black-and-white lane picture onto this computer
# Each press of "Save B/W photo" makes a new file in the bw_photos folder next to this script

import os
from datetime import datetime

import requests
from flask import Blueprint, jsonify

from web_config import PI_IP
from user_log import write_log

photos_bp = Blueprint("photos", __name__)

# Folder on this computer where the pictures are saved
PHOTO_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bw_photos")


# Downloads one picture from the robot and saves it with the date and time in its name
def _save(plain, name):
    url = f"http://{PI_IP}:5001/bw_snapshot" + ("?plain=1" if plain else "")
    reply = requests.get(url, timeout=5)
    reply.raise_for_status()
    path = os.path.join(PHOTO_FOLDER, name)
    with open(path, "wb") as f:
        f.write(reply.content)
    return path


@photos_bp.route("/save_bw_photo", methods=["POST"])
def save_bw_photo():
    os.makedirs(PHOTO_FOLDER, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    try:
        # One with the lane lines drawn on it, and one plain black-and-white picture
        lines = _save(False, f"bw_{stamp}_lines.png")
        _save(True, f"bw_{stamp}_plain.png")
    except Exception as exc:
        log_line = write_log("save_bw_photo", {"status": "failed", "reason": str(exc)})
        return jsonify({"saved": False, "log_line": log_line}), 502
    log_line = write_log("save_bw_photo", {"status": "saved bw_photos/" + os.path.basename(lines)})
    return jsonify({"saved": True, "folder": PHOTO_FOLDER, "log_line": log_line})
