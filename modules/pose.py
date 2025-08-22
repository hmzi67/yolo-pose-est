from typing import Dict, List, Optional, Tuple
import numpy as np
from ultralytics import YOLO

class PoseEstimator:
    def __init__(self, model_path: str = "yolov8n-pose.pt", device: str = "auto"):
        self.model = YOLO(model_path)
        self.device = device

    def infer(self, frame) -> Dict:
        results = self.model.predict(source=frame, device=self.device, verbose=False)
        if not results:
            return {"keypoints": [], "boxes": []}
        
        r = results[0]
        kpts = r.keypoints
        boxes = r.boxes

        keypoints_xy: List[np.ndarray] = []
        if kpts is not None and kpts.xy is not None:
            for person in kpts.xy:
                keypoints_xy.append(person.cpu().numpy())

        boxes_xyxy: List[np.ndarray] = []
        if boxes is not None and boxes.xyxy is not None:
            for b in boxes.xyxy:
                boxes_xyxy.append(b.cpu().numpy())

        return {"keypoints": keypoints_xy, "boxes": boxes_xyxy}

    @staticmethod
    def select_primary_person(keypoints_list: List[np.ndarray], boxes_list: List[np.ndarray]) -> Optional[np.ndarray]:
        if not keypoints_list:
            return None
        # Select person with largest bounding box (closest to camera)
        if boxes_list and len(boxes_list) == len(keypoints_list):
            areas = [float((b[2]-b[0])*(b[3]-b[1])) for b in boxes_list]
            idx = int(np.argmax(areas))
            return keypoints_list[idx]
        return keypoints_list[0]