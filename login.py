# Checks a username and password against the database and logs the user in

# Imports SQLite for database operations
import sqlite3

from flask import Blueprint, redirect, request, session

login_bp = Blueprint("login", __name__)


# Accepts POST requests submitted to /login
@login_bp.route("/login", methods=["POST"])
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
