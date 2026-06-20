from ultralytics import YOLO
import cv2
import numpy as np
from collections import defaultdict

# =====================================
# LOAD MODEL
# =====================================
model = YOLO("yolov8n.pt")

# =====================================
# VIDEO
# =====================================
video_path = "9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi"

cap = cv2.VideoCapture(video_path)

# =====================================
# ROI (UNCHANGED)
# =====================================
roi = np.array([
    [450, 50],
    [550, 50],
    [1280, 720],
    [0, 720]
], dtype=np.int32)

# =====================================
# PERSPECTIVE POINTS
# =====================================
src = np.float32([
    [300, 100],   # top-left
    [820, 100],   # top-right
    [1000, 720],  # bottom-right
    [0, 720]      # bottom-left
])

# src = np.float32([
#     [450, 50],
#     [550, 50],
#     [1280, 720],
#     [0, 720]
# ])

# =====================================
# BIRD EYE SIZE
# =====================================
bird_width = 800
bird_height = 1200

dst = np.float32([
    [0, 0],
    [bird_width, 0],
    [bird_width, bird_height],
    [0, bird_height]
])

# =====================================
# HOMOGRAPHY
# =====================================
H = cv2.getPerspectiveTransform(src, dst)

# =====================================
# ID MAPPING
# =====================================
id_map = {}
next_serial_id = 1

# =====================================
# TRAJECTORIES
# =====================================
trajectories = defaultdict(list)

# =====================================
# MAIN LOOP
# =====================================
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
        verbose=False
    )

    # =====================================
    # DRAW ROI
    # =====================================
    cv2.polylines(
        frame,
        [roi],
        True,
        (0, 0, 255),
        2
    )

    # =====================================
    # BIRD EYE WARP
    # =====================================
    bird_warp = cv2.warpPerspective(
        frame,
        H,
        (bird_width, bird_height)
    )

    # =====================================
    # TRAJECTORY CANVAS
    # =====================================
    bird_view = bird_warp.copy()

    # =====================================
    # DETECTIONS
    # =====================================
    if (
        len(results) > 0
        and results[0].boxes is not None
        and results[0].boxes.id is not None
    ):

        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy().astype(int)

        for box, track_id in zip(boxes, track_ids):

            x1, y1, x2, y2 = box

            # =====================================
            # FOOT POINT
            # =====================================
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            # ROI CHECK
            if cv2.pointPolygonTest(
                roi,
                (foot_x, foot_y),
                False
            ) < 0:
                continue

            # =====================================
            # SERIAL ID
            # =====================================
            if track_id not in id_map:
                id_map[track_id] = next_serial_id
                next_serial_id += 1

            serial_id = id_map[track_id]

            # =====================================
            # PERSPECTIVE TRANSFORM
            # =====================================
            point = np.array(
                [[[foot_x, foot_y]]],
                dtype=np.float32
            )

            transformed = cv2.perspectiveTransform(
                point,
                H
            )

            bx = int(transformed[0][0][0])
            by = int(transformed[0][0][1])

            # Keep inside bird-eye frame
            bx = max(
                0,
                min(bx, bird_width - 1)
            )

            by = max(
                0,
                min(by, bird_height - 1)
            )

            # =====================================
            # SAVE TRAJECTORY
            # =====================================
            trajectories[serial_id].append(
                (bx, by)
            )

            # Keep only recent points
            if len(trajectories[serial_id]) > 100:
                trajectories[serial_id].pop(0)

            # =====================================
            # DRAW ORIGINAL VIDEO
            # =====================================
            cv2.rectangle(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (foot_x, foot_y),
                5,
                (255, 0, 0),
                -1
            )

            cv2.putText(
                frame,
                f"ID {serial_id}",
                (int(x1), int(y1) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    # =====================================
    # DRAW TRAJECTORIES
    # =====================================
    for pid, pts in trajectories.items():

        if len(pts) < 2:
            continue

        for i in range(1, len(pts)):

            cv2.line(
                bird_view,
                pts[i - 1],
                pts[i],
                (0, 255, 255),
                2
            )

        cv2.circle(
            bird_view,
            pts[-1],
            6,
            (0, 0, 255),
            -1
        )

        cv2.putText(
            bird_view,
            str(pid),
            pts[-1],
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

    # =====================================
    # SHOW WINDOWS
    # =====================================
    cv2.imshow(
        "Original Tracking",
        frame
    )

    cv2.imshow(
        "Bird Eye View",
        bird_warp
    )

    cv2.imshow(
        "Bird Eye Trajectories",
        bird_view
    )

    key = cv2.waitKey(1)

    if key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print()
print("======================")
print("Bird Eye Analysis Done")
print("======================")
print(
    f"Unique Persons: {next_serial_id - 1}"
)