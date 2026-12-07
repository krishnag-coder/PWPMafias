# Robot settings: camera, calibration, lane detection and motor trim

# Imports JSON for parsing and saving data files
import json

# Imports OS utilities for file and directory path management
import os

# Defines the default width of the camera video stream in pixels
CAMERA_WIDTH = 640

# Defines the default height of the camera video stream in pixels
CAMERA_HEIGHT = 480

# Sets the target frames per second for the camera capture
CAMERA_FPS = 30

# Sets the compression quality (1-100) for streaming JPEG video frames over HTTP
JPEG_QUALITY = 70

# Defines the default 4 corner points of a single floor tile in the camera view
# Stored as fractions (0.0 to 1.0) of the image width and height:
# Order: top-left, top-right, bottom-right, bottom-left
CALIB_TILE = [(0.251, 0.319), (0.791, 0.319), (0.859, 0.707), (0.164, 0.707)]

# Sets the file path where camera calibration coordinates are loaded from locally
CALIB_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")

# Attempts to load saved calibration coordinates from calib.json if it exists
try:
    with open(CALIB_FILE) as _f:
        CALIB_TILE = [tuple(p) for p in json.load(_f)["tile"]]
    print("Loaded camera calibration from", CALIB_FILE)
except (OSError, ValueError, KeyError):
    pass

# Defines the gap distance between the two lane tapes in floor tiles
LANE_WIDTH_TILES = 1.0

# Sets the minimum brightness contrast required to distinguish tape from the floor
MIN_CONTRAST = 16

# Defines default motor speed offsets to prevent the robot from drifting sideways
MOTOR_TRIM = {"forward": 0, "backward": 0}
