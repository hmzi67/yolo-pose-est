import argparse
import cv2
import numpy as np

from modules.camera import Camera
from modules.preprocess import Preprocessor
from modules.pose import PoseEstimator
from modules.utils import EmaSmoother
from modules.exercise import SquatCounter, SquatConfig
from modules.feedback import Voice, Visual
from modules.ui import UI

def parse_args():
    ap = argparse.ArgumentParser(description='Real-time Exercise Monitor')
    ap.add_argument('--source', type=str, default='0', help='0 for webcam or path to video')
    ap.add_argument('--model', type=str, default='models/yolov8n-pose.pt', help='YOLO-Pose model path')
    ap.add_argument('--device', type=str, default='auto', choices=['auto','cpu','cuda'], help='Processing device')
    ap.add_argument('--exercise', type=str, default='squat', choices=['squat'], help='Exercise type')
    ap.add_argument('--alpha', type=float, default=0.35, help='EMA smoothing factor (0..1)')
    ap.add_argument('--show', action='store_true', help='Show debug visualization')
    return ap.parse_args()

def to_source(src: str):
    """Convert string source to int (webcam) or keep as string (file path)"""
    try:
        return int(src)
    except ValueError:
        return src

def main():
    args = parse_args()
    
    # Initialize components
    cam = Camera(to_source(args.source))
    prep = Preprocessor()
    pose = PoseEstimator(args.model, args.device)
    
    smoother = EmaSmoother(alpha=args.alpha)
    counter = SquatCounter(SquatConfig())
    voice = Voice()
    
    print(f"🚀 Starting Exercise Monitor")
    print(f"📹 Source: {args.source}")
    print(f"🤖 Model: {args.model}")
    print(f"⚡ Device: {args.device}")
    print(f"🏋️ Exercise: {args.exercise}")
    print("Press ESC to quit\n")
    
    try:
        for frame in cam.frames():
            # Preprocess frame
            raw = prep.to_model_input(frame)
            
            # Pose detection
            out = pose.infer(raw)
            joints_list = out.get('keypoints', [])
            boxes_list = out.get('boxes', [])
            joints = pose.select_primary_person(joints_list, boxes_list)
            
            # Temporal smoothing
            if joints is not None:
                joints = smoother.step(joints)
                joints = np.array(joints, dtype=np.float32)
            
            # Exercise analysis
            status = counter.update(joints)
            
            # Render visualization
            vis = UI.draw_skeleton(frame.copy(), joints)
            vis = Visual.hud(vis, status['reps'], status['state'], status.get('knee_angle', 0))
            vis = Visual.banner(vis, status.get('hint'))
            
            # Voice feedback (throttled)
            voice.say(status.get('hint'))
            
            # Display
            cv2.imshow('Exercise Monitor (YOLO-Pose)', vis)
            
            # Exit on ESC key
            if cv2.waitKey(1) & 0xFF == 27:
                break
                
    except KeyboardInterrupt:
        print("\n⏹️ Stopping...")
    finally:
        cam.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")

if __name__ == '__main__':
    main()