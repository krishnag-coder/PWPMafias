
# Main entry point for the whole project
#
#   python main.py           -> starts the website (on the computer)
#   python main.py robot     -> starts the robot server (on the Raspberry Pi), test page at http://<PI_IP>:5001/
#
# The database is set up separately by running: python init_database.py

import sys


# Builds the website from its parts and starts it on port 5000
def start_website():
    from web_app import app
    import security, pages, login, create_user, controls, photos

    # Blocks private files (database, .env, code, log)
    app.register_blueprint(security.security_bp)
    # Login, signup and main control pages
    app.register_blueprint(pages.pages_bp)
    # Logging in
    app.register_blueprint(login.login_bp)
    # Creating a new user
    app.register_blueprint(create_user.create_user_bp)
    # Robot control buttons (these use pi_api.py and user_log.py)
    app.register_blueprint(controls.controls_bp)
    # Saving the robot's black-and-white picture into the bw_photos folder
    app.register_blueprint(photos.photos_bp)

    # Starts the Flask development server on port 5000
    # debug=True enables debugging and automatic reloading
    app.run(debug=True, port=5000)


# Builds the robot server from its parts and starts it on port 5001
def start_robot():
    from robot_app import app
    # Importing these starts the camera (with lane detection) and the motor controller
    import camera_routes
    try:
        import motor_routes
    except Exception as exc:
        print("ERROR: could not start the motor driver:", repr(exc))
        print("Check: the motor HAT is on the Pi, I2C is enabled (sudo raspi-config > Interface > I2C),")
        print("       'i2cdetect -y 1' shows 40, smbus2 is installed and the virtual environment is active.")
        sys.exit(1)
    import robot_test_page

    # Video feeds, lane status and snapshots
    app.register_blueprint(camera_routes.camera_bp)
    # Movement commands and motor trim
    app.register_blueprint(motor_routes.motor_bp)
    # Test page with calibration and mode buttons (open http://<PI_IP>:5001/)
    app.register_blueprint(robot_test_page.test_page_bp)

    # Runs the Flask web application server when the script is executed directly
    app.run(host="0.0.0.0", port=5001, threaded=True)


# Runs this block only when the Python file is executed directly
# Picks what to start based on the word typed after "python main.py"
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "website"
    if mode == "robot":
        start_robot()
    else:
        start_website()
