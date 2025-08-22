import cv2
import numpy as np

# COCO skeleton connections
SKELETON = [
    (5, 7), (7, 9),   # left arm
    (6, 8), (8, 10),  # right arm
    (5, 6),           # shoulders
    (5, 11), (6, 12), # torso upper
    (11, 12),         # hips
    (11, 13), (13, 15), # left leg
    (12, 14), (14, 16), # right leg
]

class UI:
    @staticmethod
    def draw_skeleton(frame, joints, radius: int = 4):
        """Draw pose skeleton with keypoints and connections"""
        if joints is None:
            return frame
        
        # Draw skeleton lines
        for a, b in SKELETON:
            if a < len(joints) and b < len(joints):
                pa = tuple(map(int, joints[a]))
                pb = tuple(map(int, joints[b]))
                cv2.line(frame, pa, pb, (0, 255, 0), 2)
        
        # Draw keypoints
        for (x, y) in joints:
            cv2.circle(frame, (int(x), int(y)), radius, (255, 0, 0), -1)
        
        return frame