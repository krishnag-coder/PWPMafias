# Shows the HTML pages: login, signup and the main control page

from flask import Blueprint, render_template

pages_bp = Blueprint("pages", __name__)


# Both "/" and "/login.html" display the login page
@pages_bp.route("/")
@pages_bp.route("/login.html")
def show_login():
    # Finds and renders login.html
    return render_template("login.html")


# Displays the signup page when the user visits /signup.html
@pages_bp.route("/signup.html")
def show_signup():
    return render_template("signup.html")


# Displays the main control page when the user visits /main_page.html
@pages_bp.route("/main_page.html")
def show_main_page():
    return render_template("main_page.html")
