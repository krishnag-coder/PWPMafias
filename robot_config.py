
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

# Live black-and-white settings saved from the test page (used instead of the values above)
BW_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bw_settings.json")

# Calibration made from the lane itself with the "Auto-calibrate" button (None until it is used)
LANE_HOMOGRAPHY = None

# Attempts to load saved calibration coordinates from calib.json if it exists
try:
    with open(CALIB_FILE) as _f:
        _saved = json.load(_f)
    if "tile" in _saved:
        CALIB_TILE = [tuple(p) for p in _saved["tile"]]
    LANE_HOMOGRAPHY = _saved.get("lane_homography")
    print("Loaded camera calibration from", CALIB_FILE,
          "(with lane auto-calibration)" if LANE_HOMOGRAPHY else "")
except (OSError, ValueError, KeyError):
    pass

# ---------------------------------------------------------------
# Lane measurements in INCHES (measure these on the real track)
# ---------------------------------------------------------------

# Size of ONE floor tile: the same tile whose 4 corners are in CALIB_TILE
TILE_INCHES = 12.0

# Width of the tape itself
TAPE_WIDTH_INCHES = 2.0

# Distance between the two lane lines
LANE_WIDTH_INCHES = 18.0

# Where the 18 inches was measured: "center" (middle of tape to middle of tape),
# "inside" (inner edge to inner edge) or "outside" (outer edge to outer edge)
LANE_WIDTH_MEASURED = "center"

# Distance between the middles of the two tapes, worked out from the settings above
LANE_WIDTH_CENTER_INCHES = {"center": LANE_WIDTH_INCHES,
                            "inside": LANE_WIDTH_INCHES + TAPE_WIDTH_INCHES,
                            "outside": LANE_WIDTH_INCHES - TAPE_WIDTH_INCHES}[LANE_WIDTH_MEASURED]

# The same lane width measured in floor tiles (kept for older code that uses tiles)
LANE_WIDTH_TILES = LANE_WIDTH_CENTER_INCHES / TILE_INCHES

# How the middle line is worked out (can be changed live from the test page):
#   "A" = fixed 18 inch width in the bird's-eye view
#   "B" = learns the real width in the bird's-eye view at every distance (fixes small calibration errors)
#   "C" = middle of the two lines in the camera image itself (does not depend on calibration when both lines are seen)
LANE_MODE = "A"

# Size of the bird's-eye view in inches and its resolution
BEV_WIDTH_INCHES = 64.0
BEV_DEPTH_INCHES = 56.0
PX_PER_INCH = 8.0

# How far ahead of the bottom of the camera view the offset and heading are measured
LOOKAHEAD_INCHES = 12.0

# Sets the minimum brightness contrast required to distinguish tape from the floor
MIN_CONTRAST = 16

# ---------------------------------------------------------------
# Black-and-white tape detection (no color detection is used)
# These can also be changed live on the test page; the test page saves them to bw_settings.json
# ---------------------------------------------------------------

# Which part of the camera picture is turned into black and white:
#   "gray"  = normal black-and-white conversion
#   "red"   = the red part of the picture only (pink, orange and red tape look much brighter here)
#   "green" / "blue" = the green or blue part only
# Pink, orange or red tape on grey tiles is nearly invisible in normal gray, so "red" is the default
BW_CHANNEL = "red"

# Is the tape LIGHTER or DARKER than the floor in the black-and-white picture?
#   "light" = only light lines count as tape (dark things like chair legs and shadows are ignored)
#   "dark"  = only dark lines count as tape
#   "both"  = either
TAPE_SHADE = "light"

# How picky the black-and-white conversion is (higher = only very clear tape, lower = fainter tape)
BW_SENSITIVITY = 4.0

# What the lane video feed shows: "bw" = the black-and-white picture the detector uses, with the
# lines drawn on it; "color" = the normal camera picture with the lines drawn on it
FEED_STYLE = "bw"

# Highest polynomial degree used for the curved lines (higher follows sharper bends)
MAX_POLY_DEGREE = 4

# Defines default motor speed offsets to prevent the robot from drifting sideways
MOTOR_TRIM = {"forward": 0, "backward": 0}

# ---------------------------------------------------------------
# Motor driver chip (PCA9685) settings
# ---------------------------------------------------------------

# I2C bus number and chip address (bus 1, address 0x40 on the Raspberry Pi motor HAT)
MOTOR_I2C_BUS = 1
MOTOR_I2C_ADDRESS = 0x40

# PWM frequency for the motor speed signal
MOTOR_PWM_FREQ = 50

# Lowest motor power (0-100) used for any movement, so slow speeds still turn the wheels.
# A speed of 45 from the website becomes 25 + 45% of the rest = about 59% power.
# Set to 0 to use the website speed exactly.
MOTOR_MIN_POWER = 25

# Loads black-and-white settings saved from the test page, if there are any
try:
    with open(BW_FILE) as _f:
        _bw = json.load(_f)
    BW_CHANNEL = _bw.get("channel", BW_CHANNEL)
    TAPE_SHADE = _bw.get("shade", TAPE_SHADE)
    BW_SENSITIVITY = float(_bw.get("sensitivity", BW_SENSITIVITY))
    FEED_STYLE = _bw.get("feed", FEED_STYLE)
    print("Loaded black-and-white settings from", BW_FILE, _bw)
except (OSError, ValueError):
    pass
