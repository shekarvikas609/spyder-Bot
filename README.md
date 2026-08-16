# SPYDER BOT — Surveillance & Landmine Detection System

IoT surveillance bot for real-time object and landmine detection using
computer vision on embedded hardware.

## Problem

Manual surveillance and mine detection in hazardous terrain puts people
directly in harm's way. The goal was a remote-operated bot that could
handle the detection work instead, using computer vision on embedded
hardware.

## Approach

1. Engineered an IoT-based surveillance bot with a live camera feed and a
   multi-sensor suite, controlled through Raspberry Pi/Arduino.
2. Applied Python-based computer vision with OpenCV to detect objects and
   simulated landmines from the live feed in real time.
3. Served the live detection feed and controls through Flask.
4. Tested the full system in a simulated scenario, using flat discs as
   safe stand-ins for buried ordnance, as a final-year capstone project.

## Tech stack

Python, OpenCV, Computer Vision, IoT, Raspberry Pi / Arduino, Flask

## How detection works

- **Object detector** — MOG2 background subtraction + contour filtering to
  flag anything moving/present in frame.
- **Landmine detector** — a classical-CV heuristic (Canny edges → contour
  circularity + size filtering) that flags disc-shaped objects, standing
  in for the buried-ordnance signature used in the safe test scenario. No
  external model weights required, so it runs anywhere OpenCV runs.
  Swap `LandmineDetector` in `detection.py` for a trained model if you have
  labeled data later.

## Project structure

```
spyder-bot/
├── app.py            # Flask server: MJPEG feed + drive controls + sensor endpoint
├── detection.py       # ObjectDetector + LandmineDetector (OpenCV)
├── hardware.py         # Chassis + SensorSuite — talks to real GPIO if present,
│                       #   otherwise runs in simulated mode automatically
├── requirements.txt
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Run it locally

```bash
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:5000
```

- If a webcam is available, the live feed uses it.
- If not (or on a headless server), the app automatically falls back to a
  synthetic test feed with a moving disc, so the detection pipeline and
  dashboard are still fully demoable.
- `hardware.py` auto-detects `RPi.GPIO`. Without a Raspberry Pi it runs in
  simulated mode — drive commands and sensor readings still work end-to-end
  for demo purposes, they just don't move real motors.

## Deploying to real hardware

Wire the drive motors to the BCM pins in `PIN_MAP` in `hardware.py`, and
implement the ADC reads for the ultrasonic + metal-detector sensors in
`SensorSuite.read()`. Everything else (vision pipeline, Flask server,
dashboard) works unchanged.
