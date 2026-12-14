
# Test page for the robot: live lane overlay, debug view, lane status,
# middle line mode buttons (A/B/C), tile-corner calibration and auto-calibration
# Open http://<PI_IP>:5001/ in a browser while "python3 main.py robot" is running

# Imports json for saving the calibration file
import json

# Imports time for short waits while collecting camera frames
import time

# Imports NumPy for comparing camera frames
import numpy as np

from flask import Blueprint, jsonify, Response, request

from robot_config import CALIB_FILE, TILE_INCHES, BW_FILE
from video_stream import _encode
from camera import pi_camera
from lane_detector import lane_detector, LaneDetector

test_page_bp = Blueprint("test_page", __name__)


# ================================================================
# Test page: open http://<PI_IP>:5001/ to test and calibrate the lane detection
# ================================================================
TEST_PAGE = """<!doctype html><html><head><title>Lane detection test</title>
<style>body{font-family:Arial;background:#111;color:#eee;margin:14px}
.row{display:flex;gap:12px;flex-wrap:wrap}.box{background:#222;padding:8px;margin-bottom:8px}
img{width:480px;display:block}pre{font-size:14px;margin:0}
button{font-size:16px;margin:3px;padding:6px 12px}.on{background:#4c4;color:#000}
a{color:#8cf}</style></head><body>
<h2>Lane detection test</h2>
<div class="box">Middle line mode:
<button id="mA" onclick="mode('A')">A: fixed width</button>
<button id="mB" onclick="mode('B')">B: learns width</button>
<button id="mC" onclick="mode('C')">C: camera-image middle</button><br>
Calibration:
<button onclick="startClick()">1. Click tile corners</button>
<button onclick="autocal()">2. Auto-calibrate from lane</button>
<button onclick="post('/reset_calibration')">Undo auto-calibration</button>
<b id="msg"></b></div>
<div class="box" id="cal" style="display:none"><b id="calmsg"></b><br>
<canvas id="cv" width="640" height="480" style="width:640px;cursor:crosshair"></canvas><br>
<button onclick="saveCal()">Save these 4 corners</button><button onclick="startClick()">Start again</button>
<button onclick="document.getElementById('cal').style.display='none'">Cancel</button></div>
<div class="box">Black and white:
tape is <button id="sh_light" onclick="bw({shade:'light'})">lighter than floor</button><button id="sh_dark" onclick="bw({shade:'dark'})">darker</button><button id="sh_both" onclick="bw({shade:'both'})">either</button>
&nbsp; made from <button id="ch_gray" onclick="bw({channel:'gray'})">gray</button><button id="ch_red" onclick="bw({channel:'red'})">red</button><button id="ch_green" onclick="bw({channel:'green'})">green</button><button id="ch_blue" onclick="bw({channel:'blue'})">blue</button><br>
sensitivity <button onclick="bw({sensitivity:sens-0.5})">more tape</button><b id="sens"></b><button onclick="bw({sensitivity:sens+0.5})">less tape</button>
&nbsp; feed shows <button id="fd_bw" onclick="bw({feed:'bw'})">black and white</button><button id="fd_color" onclick="bw({feed:'color'})">colour camera</button>
&nbsp; <a href="/bw_snapshot" download="bw_lines.png">Save B/W photo</a> | <a href="/bw_snapshot?plain=1" download="bw_plain.png">Save B/W photo (no lines)</a></div>
<div class="row">
<div class="box"><b>Lane overlay</b><img src="/video_feed_lanes"></div>
<div class="box"><b>Bird's-eye debug (white = tape)</b><img src="/video_feed_debug"></div>
<div class="box"><b>Lane status</b><pre id="s">waiting...</pre>
<p><a href="/snapshot" download="snapshot.jpg">Save camera image</a><br>
<a href="/debug_snapshot" download="debug.jpg">Save debug image</a></p></div></div>
<script>
function show(t){document.getElementById('msg').textContent=' '+t}
function post(u){fetch(u,{method:'POST'}).then(r=>r.json()).then(j=>show(j.message))}
function mode(m){fetch('/lane_mode/'+m,{method:'POST'}).then(r=>r.json()).then(j=>show(j.message))}
function autocal(){show('auto-calibrating, keep the robot still...');post('/auto_calibrate')}
let sens=4;
function mark(p,v){document.querySelectorAll('[id^='+p+'_]').forEach(b=>b.className=(b.id==p+'_'+v?'on':''))}
function showBw(j){sens=j.sensitivity;document.getElementById('sens').textContent=' '+sens+' ';
 mark('sh',j.shade);mark('ch',j.channel);mark('fd',j.feed)}
function bw(o){fetch('/bw_settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(o)})
 .then(r=>r.json()).then(j=>{showBw(j);show(j.message)})}
fetch('/bw_settings').then(r=>r.json()).then(showBw);
setInterval(()=>fetch('/lane_status').then(r=>r.json()).then(j=>{
 document.getElementById('s').textContent=JSON.stringify(j,null,2);
 for(const m of 'ABC')document.getElementById('m'+m).className=(j.mode==m?'on':'')}),400)
let pts=[],names=['TOP-LEFT (far left)','TOP-RIGHT (far right)','BOTTOM-RIGHT (near right)','BOTTOM-LEFT (near left)'],img=new Image();
function startClick(){pts=[];document.getElementById('cal').style.display='block';
 img.onload=draw;img.src='/snapshot?'+Date.now()}
function draw(){const c=document.getElementById('cv'),x=c.getContext('2d');x.drawImage(img,0,0,640,480);
 x.strokeStyle='#ff0';x.fillStyle='#ff0';x.lineWidth=2;x.beginPath();
 pts.forEach((p,i)=>{x.fillRect(p[0]-4,p[1]-4,8,8);i?x.lineTo(p[0],p[1]):x.moveTo(p[0],p[1])});
 if(pts.length==4)x.closePath();x.stroke();
 document.getElementById('calmsg').textContent=pts.length<4?'Click the '+names[pts.length]+' corner of ONE floor tile (TILE_INCHES = %TILE% in)':'Press Save'}
document.getElementById('cv').onclick=e=>{if(pts.length>=4)return;const r=e.target.getBoundingClientRect();
 pts.push([(e.clientX-r.left)*640/r.width,(e.clientY-r.top)*480/r.height]);draw()}
function saveCal(){if(pts.length<4){show('click all 4 corners first');return}
 fetch('/calibrate',{method:'POST',headers:{'Content-Type':'application/json'},
 body:JSON.stringify({tile:pts.map(p=>[p[0]/640,p[1]/480])})}).then(r=>r.json()).then(j=>{show(j.message);
 document.getElementById('cal').style.display='none'})}
</script></body></html>""".replace("%TILE%", str(TILE_INCHES))


# Flask route for the test page
@test_page_bp.route("/")
def test_page():
    return TEST_PAGE


# Flask route that gives one image of the bird's-eye debug view
@test_page_bp.route("/debug_snapshot")
def debug_snapshot():
    # Ask the camera thread to make debug images, then wait up to 2 seconds for a fresh one
    old = lane_detector.last_debug
    for _ in range(40):
        pi_camera.debug.last_request = time.time()
        if lane_detector.last_debug is not None and lane_detector.last_debug is not old:
            return Response(_encode(lane_detector.last_debug), mimetype="image/jpeg")
        time.sleep(0.05)
    return "no debug image yet, is the camera working?", 503


# Saves the current calibration to calib.json so it is used again next time
def _save_calibration():
    data = {"tile": [list(map(float, p)) for p in lane_detector.calib]}
    if lane_detector.lane_h is not None:
        data["lane_homography"] = lane_detector.lane_h.tolist()
    with open(CALIB_FILE, "w") as f:
        json.dump(data, f, indent=1)


# Flask route that switches the middle line mode (A, B or C) while running
@test_page_bp.route("/lane_mode/<mode>", methods=["POST", "GET"])
def lane_mode(mode):
    mode = mode.upper()
    if mode not in ("A", "B", "C"):
        return jsonify(message="mode must be A, B or C"), 400
    lane_detector.set_mode(mode)
    return jsonify(message="now using mode " + mode)


# Flask route that saves 4 clicked tile corners as the new calibration
@test_page_bp.route("/calibrate", methods=["POST"])
def calibrate():
    tile = (request.get_json(silent=True) or {}).get("tile")
    if not tile or len(tile) != 4:
        return jsonify(message="need 4 corners"), 400
    lane_detector.set_calibration([tuple(p) for p in tile])
    _save_calibration()
    return jsonify(message="tile calibration saved. Now put the robot on a straight part, facing along it, and press Auto-calibrate.")


# Flask route that auto-calibrates from the lane (robot on a straight part, facing along it)
@test_page_bp.route("/auto_calibrate", methods=["POST"])
def auto_calibrate():
    # Collect about 12 different camera frames
    frames, last = [], None
    for _ in range(60):
        f = pi_camera.latest_frame()
        if f is not None and (last is None or not np.array_equal(f[::40, ::40], last[::40, ::40])):
            frames.append(f)
            last = f
        if len(frames) >= 12:
            break
        time.sleep(0.05)
    # Work it out on a separate copy so the live video keeps running
    helper = LaneDetector(calib_tile=lane_detector.calib, lane_homography=None)
    ok, message = helper.auto_calibrate(frames)
    if ok:
        lane_detector.lane_h = helper.lane_h
        lane_detector._size = None
        lane_detector.bev_widths.clear()
        lane_detector.img_widths.clear()
        lane_detector.reset()
        _save_calibration()
    return jsonify(message=message), (200 if ok else 400)


# Flask route that removes the lane auto-calibration and goes back to the clicked tile
@test_page_bp.route("/reset_calibration", methods=["POST"])
def reset_calibration():
    lane_detector.set_calibration([tuple(p) for p in lane_detector.calib])
    _save_calibration()
    return jsonify(message="back to the tile calibration only")


# Returns the black-and-white settings the lane detection is using right now
def _bw_now():
    return {"channel": lane_detector.bw_channel, "shade": lane_detector.tape_shade,
            "sensitivity": lane_detector.bw_sensitivity, "feed": lane_detector.feed_style}


# Flask route to read or change the black-and-white settings (saved to bw_settings.json)
@test_page_bp.route("/bw_settings", methods=["GET", "POST"])
def bw_settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        lane_detector.set_bw(channel=data.get("channel"), shade=data.get("shade"),
                             sensitivity=data.get("sensitivity"), feed=data.get("feed"))
        with open(BW_FILE, "w") as f:
            json.dump(_bw_now(), f, indent=2)
        return jsonify(dict(_bw_now(), message="black-and-white settings saved"))
    return jsonify(_bw_now())
