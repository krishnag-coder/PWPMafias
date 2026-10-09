import sqlite3
import requests
import json
import os 
from flask import Flask, flash, redirect, render_template, request, jsonify
from dotenv import load_dotenv
load_dotenv() 
app = Flask(__name__, template_folder=".",static_folder=".",static_url_path="")
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")
PI_IP = "192.168.240.129"
PI_URL = f"http://{PI_IP}:5001/action"




def forward_to_pi(action,data_payload=None):
    try:
        response = requests.post(f"{PI_URL}/{action}",json=data_payload, timeout=2)
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Failed to reach Raspberry Pi: {e}")
        return {"status": "error", "message": "Pi unreachable"}

@app.route("/")
@app.route("/login.html")
def show_login():
    return render_template("login.html")


@app.route("/signup.html")
def show_signup():
    return render_template("signup.html")


@app.route("/main_page.html")
def show_main_page():
    return render_template("main_page.html")




@app.route("/login", methods=["POST"])
def submit():
    username = request.form.get("username")
    password = request.form.get("password")
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM users WHERE Username = ? AND Password = ?",
        (username, password),
    )
    result = cursor.fetchone()
    conn.close()
    if result:
        return redirect("/main_page.html")
    else:
        return redirect("/login.html")


@app.route("/create-account", methods=["POST"])
def create_account():
    username = request.form.get("username")
    password = request.form.get("password")
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM users WHERE Username = ?", (username,))
    result = cursor.fetchone()
    if result:
        conn.close()
        flash("Username is already being used", "error")
        return redirect("/signup.html")

    cursor.execute(
        "INSERT INTO users (Username, Password) VALUES (?, ?)",
        (username, password),
    )
    conn.commit()
    conn.close()
    return redirect("/login.html")
@app.route("/up", methods=["POST"])
def up():
    print("Action triggered: up")
    movement_data = {"speed": 90, "duration": 2.0}
    pi_status = forward_to_pi("up", data_payload=movement_data)
    return jsonify({"method": "up", "status_code": 200, "connection": "healthy", "pi_response": pi_status})

@app.route("/down", methods=["POST"])
def down():
    print("Action triggered: down")
    movement_data = {"speed": 90, "duration": 2.0}
    pi_status = forward_to_pi("down", data_payload=movement_data)
    return jsonify({"method": "down", "status_code": 200, "connection": "healthy", "pi_response": pi_status})

@app.route("/right", methods=["POST"])
def right():
    print("Action triggered: right")
    movement_data = {"speed": 80, "duration": 1.5}
    pi_status = forward_to_pi("right", data_payload=movement_data)
    return jsonify({"method": "right", "status_code": 200, "connection": "healthy", "pi_response": pi_status})

@app.route("/left", methods=["POST"])
def left():
    print("Action triggered: left")
    movement_data = {"speed": 80, "duration": 1.5}
    pi_status = forward_to_pi("left", data_payload=movement_data)
    return jsonify({"method": "left", "status_code": 200, "connection": "healthy", "pi_response": pi_status})

@app.route("/pause", methods=["POST"])
def stop():
    print("Action triggered: pause")
    pi_status = forward_to_pi("pause", data_payload={})
    return jsonify({"method": "pause", "status_code": 200, "connection": "healthy", "pi_response": pi_status})

@app.route("/play", methods=["POST"])
def play():
    print("Action triggered: play (power toggle)")
    pi_status = forward_to_pi("play", data_payload={})
    return jsonify({"method": "play", "status_code": 200, "connection": "healthy", "pi_response": pi_status})


if __name__ == "__main__":
    app.run(debug=True,port=5000)

