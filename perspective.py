from ultralytics import YOLO
import cv2
import csv
import numpy as np
from collections import defaultdict
import math

# =====================================
# LOAD MODEL
# =====================================
model = YOLO("yolov8n.pt")

# =====================================
# VIDEO
# =====================================
video_path = "9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi"

cap = cv2.VideoCapture(video_path)

fps = cap.get(cv2.CAP_PROP_FPS)

# =====================================
# ROI POLYGON
# =====================================
roi = np.array([
    [450, 50],
    [550, 50],
    [1280, 720],
    [0, 720]
], dtype=np.int32)

# =====================================
# PERSPECTIVE TRANSFORMATION
# =====================================

# IMAGE POINTS
src = np.float32([
    [450, 50],
    [550, 50],
    [1280, 720],
    [0, 720]
])

# REAL WORLD POINTS (meters)
dst = np.float32([
    [0, 0],
    [3.5, 0],
    [3.5, 22],
    [0, 22]
])

H = cv2.getPerspectiveTransform(src, dst)

# =====================================
# ID MAPPING
# =====================================
id_map = {}
next_serial_id = 1

# =====================================
# TRAJECTORY STORAGE
# =====================================
trajectories = defaultdict(list)

# =====================================
# PREVIOUS POSITION FOR SPEED
# =====================================
previous_position = {}

# =====================================
# CSV
# =====================================
with open("perspective_tracks.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "frame",
        "person_id",
        "cx",
        "cy",
        "real_x",
        "real_y",
        "speed_mps"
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

                # ROI CHECK
                if cv2.pointPolygonTest(
                    roi,
                    (cx, cy),
                    False
                ) < 0:
                    continue

                # SERIAL ID
                if track_id not in id_map:
                    id_map[track_id] = next_serial_id
                    next_serial_id += 1

                serial_id = id_map[track_id]

                # =====================================
                # PERSPECTIVE TRANSFORM
                # =====================================
                point = np.array(
                    [[[cx, cy]]],
                    dtype=np.float32
                )

                transformed = cv2.perspectiveTransform(
                    point,
                    H
                )

                real_x = float(transformed[0][0][0])
                real_y = float(transformed[0][0][1])

                # =====================================
                # SPEED
                # =====================================
                speed = 0

                if serial_id in previous_position:

                    prev_x, prev_y = previous_position[
                        serial_id
                    ]

                    distance = math.sqrt(
                        (real_x - prev_x) ** 2 +
                        (real_y - prev_y) ** 2
                    )

                    speed = distance * fps

                previous_position[serial_id] = (
                    real_x,
                    real_y
                )

                # =====================================
                # SAVE TRAJECTORY
                # =====================================
                trajectories[serial_id].append(
                    (cx, cy)
                )

                # =====================================
                # SAVE CSV
                # =====================================
                writer.writerow([
                    frame_num,
                    serial_id,
                    cx,
                    cy,
                    round(real_x, 2),
                    round(real_y, 2),
                    round(speed, 2)
                ])

                # =====================================
                # DRAW BOX
                # =====================================
                cv2.rectangle(
                    frame,
                    (int(x1), int(y1)),
                    (int(x2), int(y2)),
                    (0, 255, 0),
                    2
                )

                # CENTER
                cv2.circle(
                    frame,
                    (cx, cy),
                    4,
                    (255, 0, 0),
                    -1
                )

                # LABEL
                cv2.putText(
                    frame,
                    f"ID {serial_id}",
                    (int(x1), int(y1) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                # SPEED DISPLAY
                cv2.putText(
                    frame,
                    f"{speed:.1f} m/s",
                    (int(x1), int(y1) - 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

        # =====================================
        # DRAW TRAJECTORIES
        # =====================================
        # for pid in trajectories:

        #     pts = trajectories[pid]

        #     for i in range(1, len(pts)):

        #         cv2.line(
        #             frame,
        #             pts[i - 1],
        #             pts[i],
        #             (255, 255, 0),
        #             2
        #         )

        cv2.imshow(
            "Perspective Tracking",
            frame
        )

        key = cv2.waitKey(1)

        if key == ord("q"):
            break

        frame_num += 1

cap.release()
cv2.destroyAllWindows()

print()
print("==========================")
print("Perspective Analysis Done")
print("==========================")
print(
    f"Unique Persons: {next_serial_id - 1}"
)
print(
    "CSV Saved: perspective_tracks.csv"
)