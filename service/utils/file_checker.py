import os

def check_dataset_and_videos(dataset_path, video_files):
    print("\n=== Checking Files ===")
    
    # Dataset check
    if os.path.exists(dataset_path):
        print("✅ Dataset folder found")
        if os.path.exists(os.path.join(dataset_path, "data.yaml")):
            print("✅ data.yaml found")
        else:
            print("❌ data.yaml not found")
    else:
        print("❌ Dataset folder not found")

    # Video file check
    available_videos = []
    for video in video_files:
        if os.path.exists(video):
            print(f"✅ {video} found")
            available_videos.append(video)
        else:
            print(f"❌ {video} not found")

    return available_videos
