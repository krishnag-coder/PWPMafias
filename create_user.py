# Creates a new account in the database

# Imports SQLite for database operations
import sqlite3

from flask import Blueprint, flash, redirect, request

create_user_bp = Blueprint("create_user", __name__)


# Accepts POST requests submitted to /create-account
@create_user_bp.route("/create-account", methods=["POST"])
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
