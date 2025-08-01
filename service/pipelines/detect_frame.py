

from pipelines.setup_and_validate_model import load_model
import cv2

# Load YOLO model
model = load_model()

def detect_and_visualize_frame(frame_path: str, save_path: str = None):
    """
    Detects players in an image frame and optionally saves the output.
    """
    results = model(frame_path)  # Run YOLO inference

    # Visualize results on image
    annotated_frame = results[0].plot()

    if save_path:
        cv2.imwrite(save_path, annotated_frame)
        print(f"✅ Saved detection result to {save_path}")

    return annotated_frame
