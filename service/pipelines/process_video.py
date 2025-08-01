import cv2
import supervision as sv

def process_video_with_tracking(model, video_path, output_path, confidence_threshold=0.4):
    print(f"\n=== Processing Video: {video_path} ===")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video {video_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video properties: {width}x{height}, {fps} FPS, {total_frames} frames")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    tracker = sv.ByteTrack()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        results = model(frame, conf=confidence_threshold, verbose=False)
        if results[0].boxes is not None:
            detections = sv.Detections.from_ultralytics(results[0])
            detections = tracker.update_with_detections(detections)

            labels = []
            if detections.tracker_id is not None:
                for i, track_id in enumerate(detections.tracker_id):
                    if i < len(detections.class_id):
                        class_id = detections.class_id[i]
                        confidence = detections.confidence[i]
                        class_name = model.names[int(class_id)]
                        labels.append(f"ID:{track_id} {class_name} {confidence:.2f}")

            annotated_frame = box_annotator.annotate(frame.copy(), detections)
            annotated_frame = label_annotator.annotate(annotated_frame, detections, labels)
        else:
            annotated_frame = frame.copy()

        out.write(annotated_frame)

        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Processing: {progress:.1f}% ({frame_count}/{total_frames})")

    cap.release()
    out.release()
    print(f"Video processing complete! Output saved to: {output_path}")
