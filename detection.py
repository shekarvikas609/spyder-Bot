"""
detection.py
------------
Computer-vision pipeline for SPYDER BOT.

Two detectors run on every frame:
  1. Object detector — background-subtraction + contour analysis to flag
     any object moving/present in the camera's field of view.
  2. Landmine detector — a classical-CV heuristic that flags roughly
     circular, disc-shaped objects partially buried/obscured in the frame
     (the visual signature used to simulate buried ordnance in the
     capstone's test scenario). It combines edge detection, contour
     circularity, and size filtering rather than a trained ML model, so it
     needs no external weights and runs anywhere OpenCV runs.

Swap `LandmineDetector` for a trained model (e.g. a small YOLO/SSD checkpoint)
if you have labeled data — the rest of the pipeline (Flask streaming,
bounding-box drawing) doesn't need to change.
"""

import cv2
import numpy as np


class ObjectDetector:
    def __init__(self, min_area=800):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=False
        )
        self.min_area = min_area

    def detect(self, frame):
        mask = self.bg_subtractor.apply(frame)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            boxes.append({"bbox": (x, y, w, h), "area": area, "label": "object"})
        return boxes


class LandmineDetector:
    """
    Flags roughly-circular, disc-shaped contours — the heuristic stand-in
    used to simulate landmine detection in a safe test environment (e.g.
    flat discs placed on the ground during the capstone demo).
    """

    def __init__(self, min_area=500, max_area=15000, circularity_threshold=0.72):
        self.min_area = min_area
        self.max_area = max_area
        self.circularity_threshold = circularity_threshold

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)
        edges = cv2.Canny(blurred, 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)

        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        flags = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area or area > self.max_area:
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter == 0:
                continue
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            if circularity >= self.circularity_threshold:
                x, y, w, h = cv2.boundingRect(c)
                flags.append({
                    "bbox": (x, y, w, h),
                    "area": area,
                    "circularity": round(float(circularity), 2),
                    "label": "possible mine",
                })
        return flags


def draw_detections(frame, detections, color, label_prefix=""):
    for d in detections:
        x, y, w, h = d["bbox"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"{label_prefix}{d['label']}"
        cv2.putText(
            frame, label, (x, max(y - 8, 12)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
        )
    return frame


class VisionSystem:
    """Runs both detectors on a frame and returns an annotated copy."""

    def __init__(self):
        self.object_detector = ObjectDetector()
        self.mine_detector = LandmineDetector()

    def process(self, frame):
        objects = self.object_detector.detect(frame)
        mines = self.mine_detector.detect(frame)

        annotated = frame.copy()
        annotated = draw_detections(annotated, objects, color=(111, 227, 217))
        annotated = draw_detections(annotated, mines, color=(0, 0, 255), label_prefix="⚠ ")

        return annotated, {"objects": objects, "mines": mines}
