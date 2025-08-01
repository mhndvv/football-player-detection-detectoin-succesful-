import cv2
import os
import matplotlib.pyplot as plt

def extract_and_display_frame(video_path, frame_number=100):
    print(f"\n=== Extracting Frame {frame_number} from {video_path} ===")
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return None

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()

    if ret:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        plt.figure(figsize=(12, 8))
        plt.imshow(frame_rgb)
        plt.title(f'Frame {frame_number} from {os.path.basename(video_path)}')
        plt.axis('off')
        plt.show()
        return frame_rgb
    else:
        print("Error: Could not read frame")
        return None
