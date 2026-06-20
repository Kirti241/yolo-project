import cv2
import numpy as np

# =====================================
# VIDEO
# =====================================
video_path = "9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi"

cap = cv2.VideoCapture(video_path)

ret, frame = cap.read()

if not ret:
    print("Could not read video")
    exit()

original = frame.copy()
points = []

# =====================================
# MOUSE CALLBACK
# =====================================
def select_points(event, x, y, flags, param):

    global frame, points

    if event == cv2.EVENT_LBUTTONDOWN:

        if len(points) < 4:

            points.append((x, y))

            cv2.circle(frame, (x, y), 6, (0, 0, 255), -1)

            cv2.putText(
                frame,
                f"{x},{y}",
                (x + 10, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            print(f"Point {len(points)} = [{x}, {y}]")

            if len(points) > 1:
                cv2.line(
                    frame,
                    points[-2],
                    points[-1],
                    (255, 0, 0),
                    2
                )

            if len(points) == 4:

                cv2.line(
                    frame,
                    points[3],
                    points[0],
                    (255, 0, 0),
                    2
                )

                print("\nCopy this:")
                print("src = np.float32([")

                for p in points:
                    print(f"    [{p[0]}, {p[1]}],")

                print("])")

# =====================================
# WINDOW
# =====================================
cv2.namedWindow("Select 4 Points")
cv2.setMouseCallback(
    "Select 4 Points",
    select_points
)

while True:

    cv2.imshow(
        "Select 4 Points",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("r"):

        frame = original.copy()
        points = []

        print("Reset")

    elif key == ord("q"):
        break

cv2.destroyAllWindows()
cap.release()