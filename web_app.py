# Creates the Flask application for the website

# Allows access to environment variables
import os

# Importing config first runs load_dotenv() so SECRET_KEY is available below
import web_config

# Imports tools used to build the Flask web application
# session remembers which user is logged in
from flask import Flask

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
