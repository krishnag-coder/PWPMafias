# Website settings: environment variables, Pi address, speed and file paths

from dotenv import load_dotenv

# Allows access to environment variables
import os

# Loads environment variables from the .env file
load_dotenv()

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
BLOCKED_EXTENSIONS = (".db", ".env", ".py", ".pyc", ".txt")
