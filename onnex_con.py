from ultralytics import YOLO

# Load your YOLOv8 model
model = YOLO(r"C:\Users\vinoj\OneDrive\Documents\drone_full_data\runs\detect\train2\weights\best.pt")

# Export to ONNX format
model.export(format="onnx",opset=13)
