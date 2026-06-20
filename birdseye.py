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
# REAL BRIDGE DIMENSIONS
# =====================================
ROAD_WIDTH_M = 3.5
ROAD_LENGTH_M = 22

PIXELS_PER_METER = 50

bird_width = int(ROAD_WIDTH_M * PIXELS_PER_METER)
bird_height = int(ROAD_LENGTH_M * PIXELS_PER_METER)

# =====================================
# BRIDGE CORNERS
# (from your screenshot)
# =====================================
src = np.float32([
    [60, 60],     # top-left
    [996, 60],     # top-right
    [996, 637],    # bottom-right
    [312, 60]     # bottom-left
])

# =====================================
# DESTINATION RECTANGLE
# =====================================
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
# TRACK ID MAPPING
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

    # Draw bridge polygon
    cv2.polylines(
        frame,
        [src.astype(np.int32)],
        True,
        (255, 0, 0),
        3
    )

    # =====================================
    # BIRD-EYE BACKGROUND
    # =====================================
    bird_view = np.zeros(
        (bird_height, bird_width, 3),
        dtype=np.uint8
    )

    # Draw rectangle border
    cv2.rectangle(
        bird_view,
        (0, 0),
        (bird_width - 1, bird_height - 1),
        (255, 255, 255),
        2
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

            # =====================================
            # FOOT POINT
            # =====================================
            foot_x = int((x1 + x2) / 2)
            foot_y = int(y2)

            # Check if inside bridge
            if cv2.pointPolygonTest(
                src.astype(np.int32),
                (foot_x, foot_y),
                False
            ) < 0:
                continue

            # =====================================
            # SERIAL IDS
            # =====================================
            if track_id not in id_map:
                id_map[track_id] = next_serial_id
                next_serial_id += 1

            serial_id = id_map[track_id]

            # =====================================
            # TRANSFORM TO BIRD-EYE
            # =====================================
            point = np.array(
                [[[foot_x, foot_y]]],
                dtype=np.float32
            )

            transformed = cv2.perspectiveTransform(
                point,
                H
            )

            bx = transformed[0][0][0]
            by = transformed[0][0][1]

            bx = int(np.clip(
                bx,
                0,
                bird_width - 1
            ))

            by = int(np.clip(
                by,
                0,
                bird_height - 1
            ))

            # =====================================
            # STORE TRAJECTORY
            # =====================================
            trajectories[serial_id].append(
                (bx, by)
            )

            if len(trajectories[serial_id]) > 150:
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
                4,
                (0, 0, 255),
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
            5,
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
    # WARPED BRIDGE VIEW
    # =====================================
    warped_bridge = cv2.warpPerspective(
        frame,
        H,
        (bird_width, bird_height)
    )

    # =====================================
    # SHOW WINDOWS
    # =====================================
    cv2.imshow(
        "Original Tracking",
        frame
    )

    cv2.imshow(
        "Warped Bridge",
        warped_bridge
    )

    cv2.imshow(
        "Bird Eye Trajectories",
        bird_view
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print()
print("======================")
print("Bird Eye Analysis Done")
print("======================")
print(f"Unique Persons: {next_serial_id - 1}")