# Talks to the Raspberry Pi: sends it movement and power commands

# Allows this Flask app to send HTTP requests to the Raspberry Pi
import requests

# Used for working with JSON data
import json

from web_config import PI_URL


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
