# PWPMafias

Everything starts from `main.py`. All files stay together in this one folder.

| Command | Where | What it does |
|---|---|---|
| `python main.py robot` | Raspberry Pi | starts the robot server on port 5001 (start this first) |
| `python main.py` | computer | starts the website on port 5000, open http://localhost:5000 |
| `python init_database.py` | computer | creates `users.db` (only needed once) |

The Pi also needs the `PCA9685.py` motor driver file in this folder.
The computer needs a `.env` file here with `SECRET_KEY` and `DATABASE_PASSWORD`.

## Files

| File | What it does |
|---|---|
| `main.py` | starts the website or the robot server |
| `init_database.py` | creates the users table |
| **Website (computer)** | |
| `web_app.py` | creates the website's Flask app |
| `web_config.py` | settings, `.env`, Pi address, speed |
| `security.py` | blocks private files from being downloaded |
| `pages.py` | shows the login, signup and main pages |
| `login.py` | logging in |
| `create_user.py` | creating an account |
| `controls.py` | robot control buttons |
| `pi_api.py` | sends commands to the Pi |
| `user_log.py` | saves button presses to `user_actions.txt` |
| `*.html`, `*.css` | the web pages |
| **Robot (Raspberry Pi)** | |
| `robot_app.py` | creates the robot server's Flask app |
| `robot_config.py` | camera, calibration, lane and motor settings |
| `camera.py` | reads the camera in the background |
| `lane_detector.py` | finds the lane tape |
| `video_stream.py` | streams video to the website |
| `motors.py` | drives the motors |
| `camera_routes.py` | video feed, lane status and snapshot addresses |
| `motor_routes.py` | movement and trim addresses |
