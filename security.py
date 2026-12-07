# Stops private files from being downloaded from the project folder

from flask import Blueprint, request, abort

from web_config import BLOCKED_EXTENSIONS

security_bp = Blueprint("security", __name__)


# Hides private files from the browser (see BLOCKED_EXTENSIONS above)
@security_bp.before_app_request
def block_private_files():
    if request.path.lower().endswith(BLOCKED_EXTENSIONS):
        abort(404)
