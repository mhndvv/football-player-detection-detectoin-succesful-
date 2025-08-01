import os
from pipelines.setup_and_validate_model import load_model
from pipelines.process_video import process_video_with_tracking

# Paths
MEDIA_DIR = os.path.join(os.path.dirname(__file__), "..", "media")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output")

def main():
    print("✅ Loading YOLO model...")
    model = load_model()  # loads model from model/best.pt

    # Check media folder
    if not os.path.exists(MEDIA_DIR):
        print("❌ Media folder not found.")
        return

    # Process all mp4 videos
    for file_name in os.listdir(MEDIA_DIR):
        if file_name.endswith(".mp4"):
            video_path = os.path.join(MEDIA_DIR, file_name)
            output_path = os.path.join(OUTPUT_DIR, f"processed_{file_name}")
            print(f"🎥 Processing {video_path}...")
            process_video_with_tracking(model, video_path, output_path)
            print(f"✅ Saved processed video to {output_path}")

if __name__ == "__main__":
    main()
