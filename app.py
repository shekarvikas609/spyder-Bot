"""
app.py
------
Flask server for SPYDER BOT.

Serves:
  GET  /                 dashboard (live feed + controls + sensor readout)
  GET  /video_feed        MJPEG stream with detection boxes drawn in
  POST /control/<cmd>      drive the chassis: forward/backward/left/right/stop
  GET  /sensors            latest sensor suite reading (JSON)

Run:
    python app.py
    open http://127.0.0.1:5000
"""

import time
import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template

from detection import VisionSystem
from hardware import Chassis, SensorSuite

app = Flask(__name__)
vision = VisionSystem()
chassis = Chassis()
sensors = SensorSuite()


def get_camera():
    """Opens the default webcam. Falls back to a synthetic test pattern
    with a moving disc (to exercise the mine detector) if no camera is
    available — useful for running this on a laptop with no webcam access,
    or in CI."""
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        return cap, True
    return None, False


def synthetic_frame(t):
    frame = np.full((480, 640, 3), 30, dtype=np.uint8)
    cx = int(320 + 200 * np.sin(t / 2))
    cy = 260
    cv2.circle(frame, (cx, cy), 40, (130, 130, 130), -1)  # simulated buried disc
    cv2.rectangle(frame, (500, 80), (560, 160), (150, 70, 70), -1)  # simulated object
    cv2.putText(frame, "SIMULATED FEED (no camera found)", (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    return frame


def gen_frames():
    cap, has_camera = get_camera()
    t0 = time.time()
    try:
        while True:
            if has_camera:
                ok, frame = cap.read()
                if not ok:
                    break
            else:
                frame = synthetic_frame(time.time() - t0)

            annotated, _ = vision.process(frame)
            ok, buf = cv2.imencode(".jpg", annotated)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
    finally:
        if has_camera and cap is not None:
            cap.release()


@app.route("/")
def index():
    return render_template("index.html", simulated=chassis.simulated)


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/control/<cmd>", methods=["POST"])
def control(cmd):
    actions = {
        "forward": chassis.forward,
        "backward": chassis.backward,
        "left": chassis.left,
        "right": chassis.right,
        "stop": chassis.stop,
    }
    if cmd not in actions:
        return jsonify({"error": f"unknown command '{cmd}'"}), 400
    actions[cmd]()
    return jsonify({"status": "ok", "command": cmd, "simulated": chassis.simulated})


@app.route("/sensors")
def sensor_reading():
    return jsonify(sensors.read())


if __name__ == "__main__":
    app.run(debug=True, threaded=True)
