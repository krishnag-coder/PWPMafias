# Imports SQLite for database operations
import sqlite3
from dotenv import load_dotenv
# Allows this Flask app to send HTTP requests to the Raspberry Pi
import requests

# Used for working with JSON data
import json

# Allows access to environment variables
import os

# Used to timestamp log entries
from datetime import datetime

# Used so two button clicks can't write to the log file at the same moment
import threading

# Imports tools used to build the Flask web application
# session remembers which user is logged in
from flask import Flask, flash, redirect, render_template, request, jsonify, session, abort

# Loads environment variables from the .env file
load_dotenv()

# Creates the Flask application
# template_folder="." means HTML templates are searched for in the current directory
# static_folder="." means static files are served from the current directory
# static_url_path="" serves static files without a "/static" prefix
app = Flask(
    __name__,
    template_folder=".",
    static_folder=".",
    static_url_path=""
)

# Sets the secret key used by Flask for sessions and flash messages
# The value is read from the SECRET_KEY environment variable (put it in .env)
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")

# Stores the Raspberry Pi's IP address on the local network
PI_IP = "192.168.240.133"

# Builds the base URL used to send commands to the Raspberry Pi
PI_URL = f"http://{PI_IP}:5001/action"

# Sets the default speed for movement commands
SPEED = 45

# The log file is saved next to this script, in the project folder
# Entries are only ever appended, so it keeps growing across every run
LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "user_actions.txt")

# Because static_folder="." serves the project folder, these file types are
# blocked below so nobody can download the database, .env, code or the log
BLOCKED_EXTENSIONS = (".db", ".env", ".py", ".txt")

# Lock that makes sure only one request writes to the log at a time
log_lock = threading.Lock()


# Hides private files from the browser (see BLOCKED_EXTENSIONS above)
@app.before_request
def block_private_files():
    if request.path.lower().endswith(BLOCKED_EXTENSIONS):
        abort(404)


# Sends a command and its data to the Raspberry Pi
def forward_to_pi(action, data_payload=None):
    try:
        # Sends a POST request to the Pi's action endpoint
        # The action determines the requested operation
        # The JSON payload can contain information such as speed and duration
        # The request times out after 2 seconds if the Pi does not respond
        response = requests.post(
            f"{PI_URL}/{action}",
            json=data_payload,
            timeout=2
        )

        # Converts the Pi's JSON response into a Python dictionary
        return response.json()

    except requests.exceptions.RequestException as e:
        # Prints an error if the request fails, such as when the Pi is offline
        print(f"Failed to reach Raspberry Pi: {e}")

        # Returns an error dictionary so the rest of the application
        # can identify that the Pi could not be reached
        return {"status": "error", "message": "Pi unreachable"}


# Appends one line to the log file: time | user | action | result
def write_log(action, pi_status):
    # The username saved in the session when the user logged in
    username = session.get("username", "unknown")

    # Current date and time as text
    time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Builds the result text from the Pi's response
    result = pi_status.get("status") or pi_status.get("message") or "ok"
    if pi_status.get("reason"):
        result += f" ({pi_status['reason']})"

    line = f"[{time_str}] user={username} | action={action.upper()} | result={result}\n"

    # Append mode ("a") never erases old entries, so the file keeps growing
    # across every run of the program
    with log_lock:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line)

    # Returned so the on-screen User Log can show the exact same line
    return line.strip()


# Sends the command to the Pi, logs it to the .txt file, and builds the JSON reply
# The reply includes "log_line" so the page can display what was saved
def run_action(action, payload, extra=None):
    pi_status = forward_to_pi(action, data_payload=payload)
    log_line = write_log(action, pi_status)
    body = {"method": action, "pi_response": pi_status, "log_line": log_line}
    if extra:
        body.update(extra)
    return jsonify(body)


# Both "/" and "/login.html" display the login page
@app.route("/")
@app.route("/login.html")
def show_login():
    # Finds and renders login.html
    return render_template("login.html")


# Displays the signup page when the user visits /signup.html
@app.route("/signup.html")
def show_signup():
    return render_template("signup.html")


# Displays the main control page when the user visits /main_page.html
@app.route("/main_page.html")
def show_main_page():
    return render_template("main_page.html")


# Accepts POST requests submitted to /login
@app.route("/login", methods=["POST"])
def submit():
    # Retrieves the username and password submitted by the login form
    username = request.form.get("username")
    password = request.form.get("password")
    # Opens the SQLite database file
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    # Searches for a user with the submitted username and password
    # The question marks are placeholders that help prevent SQL injection
    cursor.execute(
        "SELECT * FROM users WHERE Username = ? AND Password = ?",
        (username, password),
    )
    # Retrieves the matching row, or None if no match exists
    result = cursor.fetchone()
    # Closes the database connection
    conn.close()
    # If a matching account exists, remember the user and go to the main page
    if result:
        # Saves the username so button clicks can be logged under this user
        session["username"] = username
        return redirect("/main_page.html")
    # Otherwise, redirect back to the login page
    else:
        return redirect("/login.html")


# Accepts POST requests submitted to /create-account
@app.route("/create-account", methods=["POST"])
def create_account():
    # Retrieves the username and password from the signup form
    username = request.form.get("username")
    password = request.form.get("password")

    # Opens the database and creates a cursor for executing SQL commands
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    # Checks whether the requested username already exists
    cursor.execute(
        "SELECT * FROM users WHERE Username = ?",
        (username,)
    )
    result = cursor.fetchone()

    # If the username is taken, close the database and return to signup
    if result:
        conn.close()

        # Stores a temporary message that can be displayed on the next page
        flash("Username is already being used", "error")

        return redirect("/signup.html")

    # Inserts the new account into the users table
    cursor.execute(
        "INSERT INTO users (Username, Password) VALUES (?, ?)",
        (username, password),
    )

    # Saves the database changes permanently
    conn.commit()

    # Closes the database connection
    conn.close()

    # Redirects the user to the login page after successful registration
    return redirect("/login.html")


@app.route("/up", methods=["POST"])
def up():
    print("Action triggered: up")
    return run_action("up", {"speed": SPEED, "duration": 2.0})


@app.route("/down", methods=["POST"])
def down():
    print("Action triggered: down")
    return run_action("down", {"speed": SPEED, "duration": 2.0})


@app.route("/right", methods=["POST"])
def right():
    print("Action triggered: right")
    return run_action("right", {"speed": SPEED, "duration": 1.5})


@app.route("/left", methods=["POST"])
def left():
    print("Action triggered: left")
    return run_action("left", {"speed": SPEED, "duration": 1.5})


@app.route("/pause", methods=["POST"])
def stop():
    print("Action triggered: pause")
    return run_action("pause", {})
@app.route("/stop_silent", methods=["POST"])
def stop_silent():
    # Stops the Pi motors without writing to the user actions text log
    pi_status = forward_to_pi("pause", data_payload={})
    return jsonify({"status": "ok", "pi_response": pi_status})
# Handles requests to toggle the device's power or play state
@app.route("/play", methods=["POST"])
def play():
    print("Action triggered: play (power toggle)")
    # Sends the play command and logs the result
    return run_action("play", {}, extra={"status_code": 200, "connection": "healthy"})


# Runs this block only when the Python file is executed directly
if __name__ == "__main__":
    # Starts the Flask development server on port 5000
    # debug=True enables debugging and automatic reloading
    app.run(debug=True, port=5000)
