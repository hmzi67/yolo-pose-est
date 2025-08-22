import cv2
import numpy as np


class Preprocessor:
    def __init__(self, target: int = 640):
        self.target = target


    def to_model_input(self, frame):
        # YOLOv8/10 pose handles resizing internally; keep raw BGR frame.
        return frame


    @staticmethod
    def bgr_to_rgb(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)