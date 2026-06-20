from ultralytics import YOLO
import cv2
import csv

# Load model
model = YOLO("yolov8n.pt")

# Video source
video_path = "9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi"

cap = cv2.VideoCapture(video_path)

# Mapping: ByteTrack ID -> Serial ID
id_map = {}
next_serial_id = 1

with open("tracks.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "frame",
        "person_id",
        "x1",
        "y1",
        "x2",
        "y2",
        "cx",
        "cy"
    ])

    frame_num = 0
    
    #for debugging
    seen_set = set()
    appearance_order = []

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],      # person only
            conf=0.3,
            iou=0.5,
            verbose=False
        )

        if (
            len(results) > 0
            and results[0].boxes is not None
            and results[0].boxes.id is not None
        ):

            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            
            #for debugging
            for track_id in track_ids:
    
                if track_id not in seen_set:
                    seen_set.add(track_id)
                    appearance_order.append(track_id)

                    print(
                        f"Frame {frame_num}: "
                        f"New ID appeared -> {track_id}"
                    )

            for box, track_id in zip(boxes, track_ids):

                # Convert ByteTrack IDs into serial IDs
                if track_id not in id_map:
                    id_map[track_id] = next_serial_id
                    next_serial_id += 1

                serial_id = id_map[track_id]

                x1, y1, x2, y2 = box

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                # Save to CSV
                writer.writerow([
                    frame_num,
                    serial_id,
                    x1,
                    y1,
                    x2,
                    y2,
                    cx,
                    cy
                ])

                # Draw box
                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2
                )

                # Draw ID
                cv2.putText(
                    frame,
                    f"ID {serial_id}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_num += 1

cap.release()
cv2.destroyAllWindows()

#for debugging
print("\nAppearance order:")
print(appearance_order)

print("Tracking complete")
print(f"Total unique persons tracked: {next_serial_id - 1}")