from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Run detection on video
results = model.predict(
    source=r"C:\Users\HP\Desktop\yolo project1\9F02C14A-7EB9-4377-971E-D1AB2BFC7382-export.avi",
    classes=[0],      # person class only
    conf=0.4,
    save=True
)

print("Detection completed")