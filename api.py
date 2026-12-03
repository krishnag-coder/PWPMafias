# Imports SQLite for database operations
import sqlite3
from dotenv import load_dotenv
# Allows this Flask app to send HTTP requests to the Raspberry Pi
import requests

# Used for working with JSON data
import json

# Allows access to environment variables
import os

# Imports tools used to build the Flask web application
from flask import Flask, flash, redirect, render_template, request, jsonify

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
# The value is read from the SECRET_KEY environment variable
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")

# Stores the Raspberry Pi's IP address on the local network
PI_IP = "192.168.240.129"

# Builds the base URL used to send commands to the Raspberry Pi
PI_URL = f"http://{PI_IP}:5001/action"

# Sets the default speed for movement commands
SPEED = 45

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
    # If a matching account exists, redirect to the main page
    if result:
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
# Handles requests to move the Raspberry Pi-controlled device forward
@app.route("/up", methods=["POST"])
def up():
    print("Action triggered: up")
    # Creates the movement settings:
    # speed = 45
    # duration = 2.0 seconds
    movement_data = {"speed": SPEED, "duration": 2.0}
    # Forwards the movement command and its settings to the Pi
    pi_status = forward_to_pi("up", data_payload=movement_data)
    return render_template("main_page.html")
# Handles requests to move the device backward
@app.route("/down", methods=["POST"])
def down():
    print("Action triggered: down")
    # Sets the speed and movement duration
    movement_data = {"speed": SPEED, "duration": 2.0}
    # Sends the backward command to the Raspberry Pi
    pi_status = forward_to_pi("down", data_payload=movement_data)
    return render_template("main_page.html")
# Handles requests to move the device right
@app.route("/right", methods=["POST"])
def right():
    print("Action triggered: right")
    # Rightward movement lasts 1.5 seconds at the configured speed
    movement_data = {"speed": SPEED, "duration": 1.5}
    # Sends the rightward command to the Pi
    pi_status = forward_to_pi("right", data_payload=movement_data)
    return render_template("main_page.html")
# Handles requests to move the device left
@app.route("/left", methods=["POST"])
def left():
    print("Action triggered: left")
    # Sets the speed and duration for leftward movement
    movement_data = {"speed": SPEED, "duration": 1.5}
    # Sends the leftward command to the Raspberry Pi
    pi_status = forward_to_pi("left", data_payload=movement_data)
    return render_template("main_page.html")
# Handles requests to pause or stop movement
@app.route("/pause", methods=["POST"])
def stop():
    print("Action triggered: pause")
    # Sends the pause command with an empty JSON object
    pi_status = forward_to_pi("pause", data_payload={})
    return render_template("main_page.html")
# Handles requests to toggle the device's power or play state
@app.route("/play", methods=["POST"])
def play():
    print("Action triggered: play (power toggle)")
    # Sends the play command with an empty JSON object
    pi_status = forward_to_pi("play", data_payload={})
    # Returns a JSON response to the client
    # method identifies the command
    # status_code is a value included in the JSON body, not the actual HTTP status
    # connection describes the connection as healthy
    # pi_response contains the Raspberry Pi's response
    return jsonify({
        "method": "play",
        "status_code": 200,
        "connection": "healthy",
        "pi_response": pi_status
    })
# Runs this block only when the Python file is executed directly
if __name__ == "__main__":
    # Starts the Flask development server on port 5000
    # debug=True enables debugging and automatic reloading
    app.run(debug=True, port=5000)
