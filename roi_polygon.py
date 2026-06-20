from ultralytics import YOLO
import cv2
import csv
import numpy as np

# -----------------------------
# LOAD MODEL
# -----------------------------
model = YOLO("yolov8n.pt")

# -----------------------------
# VIDEO
# -----------------------------
video_path = "9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi"
cap = cv2.VideoCapture(video_path)

# -----------------------------
# ROI POLYGON
# Adjust if needed
# -----------------------------
roi = np.array([
    [450, 50],
    [550, 50],
    [1280, 720],
    [0, 720]
], dtype=np.int32)

# -----------------------------
# SERIAL ID MAPPING
# -----------------------------
id_map = {}
next_serial_id = 1

# Debugging
appearance_order = []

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

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[0],
            conf=0.3,
            iou=0.5,
            verbose=False
        )

        # Draw ROI
        cv2.polylines(
            frame,
            [roi],
            True,
            (0, 0, 255),
            3
        )

        if (
            len(results) > 0
            and results[0].boxes is not None
            and results[0].boxes.id is not None
        ):

            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)

            for box, track_id in zip(boxes, track_ids):

                x1, y1, x2, y2 = box

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                # Check ROI
                if cv2.pointPolygonTest(
                    roi,
                    (cx, cy),
                    False
                ) < 0:
                    continue

                # Create serial IDs
                if track_id not in id_map:

                    id_map[track_id] = next_serial_id

                    print(
                        f"Frame {frame_num}: "
                        f"ByteTrack ID {track_id} "
                        f"-> Serial ID {next_serial_id}"
                    )

                    appearance_order.append(track_id)

                    next_serial_id += 1

                serial_id = id_map[track_id]

                # Save CSV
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

                # Bounding Box
                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2
                )

                # Center Point
                cv2.circle(
                    frame,
                    (cx, cy),
                    4,
                    (255, 0, 0),
                    -1
                )

                # SERIAL ID DISPLAY
                cv2.putText(
                    frame,
                    f"ID {serial_id}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

        cv2.imshow("ROI Tracking", frame)

        key = cv2.waitKey(1)

        if key == ord("q"):
            break

        frame_num += 1

cap.release()
cv2.destroyAllWindows()

print("\n====================")
print("Appearance order:")
print(appearance_order)
print("====================")

print(f"Total unique persons tracked: {next_serial_id - 1}")
print("Tracking complete")