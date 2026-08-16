"""
hardware.py
-----------
Thin hardware abstraction layer for the SPYDER BOT chassis.

On real hardware this talks to a Raspberry Pi's GPIO pins (or an Arduino
over serial) to drive motors and read the sensor suite. Since this repo is
meant to run and be demoed on a laptop too, it falls back to a simulated
mode automatically when RPi.GPIO / pyserial aren't available or no device
is connected — so the rest of the app (detection + Flask server) is fully
testable without the physical bot.
"""

import time

try:
    import RPi.GPIO as GPIO  # type: ignore
    HARDWARE_AVAILABLE = True
except ImportError:
    HARDWARE_AVAILABLE = False

# Motor driver pin map (BCM numbering) — adjust to match your wiring.
PIN_MAP = {
    "left_forward": 17,
    "left_backward": 18,
    "right_forward": 22,
    "right_backward": 23,
}

# Simulated ultrasonic / metal-detector sensor suite. On real hardware these
# would be read from GPIO (ultrasonic) and an analog front-end (metal
# detector coil) via an ADC.
SENSOR_NAMES = ["ultrasonic_cm", "metal_detector_signal", "battery_pct"]


class Chassis:
    """Controls the bot's drive motors."""

    def __init__(self):
        self.simulated = not HARDWARE_AVAILABLE
        self.last_command = "stop"
        if not self.simulated:
            GPIO.setmode(GPIO.BCM)
            for pin in PIN_MAP.values():
                GPIO.setup(pin, GPIO.OUT)

    def _drive(self, left_fwd, left_bwd, right_fwd, right_bwd):
        if self.simulated:
            return
        GPIO.output(PIN_MAP["left_forward"], left_fwd)
        GPIO.output(PIN_MAP["left_backward"], left_bwd)
        GPIO.output(PIN_MAP["right_forward"], right_fwd)
        GPIO.output(PIN_MAP["right_backward"], right_bwd)

    def forward(self):
        self.last_command = "forward"
        self._drive(True, False, True, False)

    def backward(self):
        self.last_command = "backward"
        self._drive(False, True, False, True)

    def left(self):
        self.last_command = "left"
        self._drive(False, True, True, False)

    def right(self):
        self.last_command = "right"
        self._drive(True, False, False, True)

    def stop(self):
        self.last_command = "stop"
        self._drive(False, False, False, False)

    def cleanup(self):
        if not self.simulated:
            GPIO.cleanup()


class SensorSuite:
    """Reads (or simulates) the ultrasonic + metal-detector sensor suite."""

    def __init__(self):
        self.simulated = not HARDWARE_AVAILABLE
        self._t0 = time.time()

    def read(self):
        if not self.simulated:
            raise NotImplementedError(
                "Wire up real ADC/GPIO reads here for your sensor board."
            )
        # Simulated but time-varying readings so a live dashboard has
        # something to plot during a demo.
        t = time.time() - self._t0
        import math
        ultrasonic_cm = 60 + 30 * math.sin(t / 3)
        metal_signal = max(0.0, 0.15 * math.sin(t / 1.7) + 0.05)
        battery_pct = max(0, 100 - t * 0.02)
        return {
            "ultrasonic_cm": round(ultrasonic_cm, 1),
            "metal_detector_signal": round(metal_signal, 3),
            "battery_pct": round(battery_pct, 1),
        }
