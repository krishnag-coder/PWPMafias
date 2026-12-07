# Web addresses for the video feeds, lane status and snapshots

from flask import Blueprint, jsonify, Response

from video_stream import _encode
from camera import pi_camera

camera_bp = Blueprint("camera", __name__)

# Defines the MJPEG streaming HTTP content type boundary
STREAM = 'multipart/x-mixed-replace; boundary=frame'

# Flask route for streaming annotated lane detection video feed
@camera_bp.route('/video_feed_lanes')
def video_feed_lanes():
    return Response(pi_camera.lanes.stream(), mimetype=STREAM)

# Flask route for streaming raw camera video feed
@camera_bp.route('/video_feed_raw')
def video_feed_raw():
    return Response(pi_camera.raw.stream(), mimetype=STREAM)

# Flask route for streaming bird's-eye debug visualization
@camera_bp.route('/video_feed_debug')
def video_feed_debug():
    return Response(pi_camera.debug.stream(), mimetype=STREAM)

# Flask route returning current lane status metrics as JSON
@camera_bp.route('/lane_status')
def lane_status():
    return jsonify(pi_camera.lane_info())

# Flask route providing a single camera snapshot image
@camera_bp.route("/snapshot")
def snapshot():
    frame = pi_camera.latest_frame()
    if frame is None:
        return "no camera frame yet", 503
    return Response(_encode(frame), mimetype="image/jpeg")
