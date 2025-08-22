import time
from typing import Optional
import cv2
import pyttsx3

class Voice:
    """Text-to-speech feedback with cooldown"""
    def __init__(self, rate: int = 180):
        self.engine = pyttsx3.init()
        self.engine.setProperty('rate', rate)
        self._last_ts = 0.0
        self.cooldown = 1.2  # seconds between voice hints

    def say(self, text: Optional[str]):
        if not text:
            return
        now = time.time()
        if now - self._last_ts < self.cooldown:
            return
        self._last_ts = now
        try:
            self.engine.say(text)
            self.engine.iterate()  # non-blocking
        except Exception:
            self.engine.runAndWait()  # fallback to blocking

class Visual:
    """Visual feedback overlays"""
    @staticmethod
    def banner(frame, text: str, y: int = 40):
        if not text:
            return frame
        cv2.rectangle(frame, (10, y-30), (10+460, y+10), (0,0,0), -1)
        cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)
        return frame

    @staticmethod
    def hud(frame, reps: int, state: str, angle: float):
        """Heads-up display with exercise stats"""
        cv2.putText(frame, f"Reps: {reps}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, f"State: {state}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, f"Knee Angle: {angle:.0f}°", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        return frame