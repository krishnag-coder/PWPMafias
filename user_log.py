# Saves every button press to user_actions.txt

# Used to timestamp log entries
from datetime import datetime

# Used so two button clicks can't write to the log file at the same moment
import threading

from flask import session

from web_config import LOG_FILE

# Lock that makes sure only one request writes to the log at a time
log_lock = threading.Lock()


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
