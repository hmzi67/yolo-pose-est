import numpy as np
from collections import defaultdict

class EmaSmoother:
    """Exponential Moving Average smoother for temporal consistency"""
    def __init__(self, alpha: float = 0.35):
        self.alpha = alpha
        self.state = defaultdict(lambda: None)

    def step(self, joints):
        if joints is None:
            return None
        smooth = []
        for j_idx, pt in enumerate(joints):
            prev = self.state[j_idx]
            if prev is None:
                self.state[j_idx] = pt
            else:
                self.state[j_idx] = self.alpha * pt + (1 - self.alpha) * prev
            smooth.append(self.state[j_idx])
        return np.array(smooth)

def angle_deg(a, b, c) -> float:
    """Calculate angle between three points in degrees"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ab = a - b
    cb = c - b
    denom = (np.linalg.norm(ab) * np.linalg.norm(cb))
    if denom == 0:
        return 0.0
    cos = np.clip(np.dot(ab, cb) / denom, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))

def dist(a, b) -> float:
    """Calculate Euclidean distance between two points"""
    return float(np.linalg.norm(np.array(a) - np.array(b)))