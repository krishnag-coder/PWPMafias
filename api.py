import sqlite3
<<<<<<< HEAD
import json
import os 
from flask import Flask, flash, redirect, render_template, request
from dotenv import load_dotenv
load_dotenv() 
app = Flask(__name__, template_folder=".",static_folder=".",static_url_path="")
app.config["SECRET_KEY"] = os.getenv("SECRET_KEY")
=======
import json 
from flask import Flask, flash, redirect, render_template, request

app = Flask(__name__, template_folder=".",static_folder=".",static_url_path="")
app.config["SECRET_KEY"] = "djfhaslkdfjhdsajflasdjfl"
>>>>>>> 4f0ae33c870c1b828538295186a0774a5f6160dd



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
@app.route("/up",methods=["POST"]) 
def up():
	return json.dumps({"method": "up","status_code": 200,"connection": "healthy"})
	print({status_code: 200, connection: "healthy"})  
@app.route("/down",methods=["POST"])
def down():
        return json.dumps({"method": "down","status_code": 200, "connection": "healthy"}) 
        print({status_code: 200, connection: "healthy"}) 


@app.route("/right",methods=["POST"])
def right():
        return json.dumps({"method": "right","status_code": 200, "connection": "healthy"}) 
        print({status_code: 200, connection: "healthy"}) 


@app.route("/left",methods=["POST"])
def left():
        return json.dumps({"method": "left","status_code": 200, "connection": "healthy"}) 
        print({status_code: 200, connection: "healthy"}) 


@app.route("/play",methods=["POST"])
def play():
        return json.dumps({"method": "play","status_code": 200, "connection": "healthy"}) 
        print({status_code: 200, connection: "healthy"}) 


@app.route("/pause",methods=["POST"])
def pause():
        return json.dumps({"method": "pause","status_code": 200, "connection": "healthy"}) 
        print({status_code: 200, connection: "healthy"}) 




if __name__ == "__main__":
    app.run(debug=True)

