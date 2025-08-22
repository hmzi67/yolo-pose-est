from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
from .utils import angle_deg

# COCO keypoint indices
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANK, R_ANK = 15, 16
L_SH, R_SH = 5, 6

@dataclass
class SquatConfig:
    down_threshold: float = 100.0    # Knee angle threshold for down phase
    up_threshold: float = 150.0      # Knee angle threshold for up phase
    min_cycle_frames: int = 6        # Minimum frames to confirm state change

class SquatCounter:
    def __init__(self, cfg: SquatConfig = SquatConfig()):
        self.cfg = cfg
        self.state = "up"
        self.reps = 0
        self.frames_in_state = 0

    def _knee_angle_pair(self, joints: np.ndarray):
        """Calculate average knee angle from both legs"""
        lk = angle_deg(joints[L_HIP], joints[L_KNEE], joints[L_ANK])
        rk = angle_deg(joints[R_HIP], joints[R_KNEE], joints[R_ANK])
        return (lk + rk) / 2.0

    def update(self, joints: Optional[np.ndarray]) -> Dict:
        if joints is None:
            return {"reps": self.reps, "state": self.state, "hint": "No person detected"}

        knee_angle = self._knee_angle_pair(joints)
        hint = None

        # State machine for rep counting
        if self.state == "up":
            if knee_angle < self.cfg.down_threshold:
                self.frames_in_state += 1
                if self.frames_in_state >= self.cfg.min_cycle_frames:
                    self.state = "down"
                    self.frames_in_state = 0
            else:
                self.frames_in_state = 0
                
        elif self.state == "down":
            if knee_angle > self.cfg.up_threshold:
                self.frames_in_state += 1
                if self.frames_in_state >= self.cfg.min_cycle_frames:
                    self.state = "up"
                    self.reps += 1
                    self.frames_in_state = 0
            else:
                self.frames_in_state = 0

        # Posture feedback
        if knee_angle > 170:
            hint = "Not squatting — start bending knees"
        elif knee_angle < 60:
            hint = "Too low — reduce depth"

        return {
            "reps": self.reps, 
            "state": self.state, 
            "hint": hint, 
            "knee_angle": knee_angle
        }