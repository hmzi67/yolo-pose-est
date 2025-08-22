import cv2
from typing import Generator, Union


class Camera:
    def __init__(self, source: Union[int, str] = 0, width: int = 1280, height: int = 720, fps: int = 30):
        self.cap = cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open source: {source}")


    def frames(self) -> Generator:
        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            yield frame


    def release(self):
        if self.cap:
            self.cap.release()