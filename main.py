from ultralytics import YOLO

model = YOLO("weights.pt")

results = model.predict("input/video_1.mp4", save=True)
print(results)

print("====================")

for box in results[0].boxes:
    print(box)

