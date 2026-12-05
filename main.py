from ultralytics import YOLO

model = YOLO("yolo26x")

results = model.predict("input_videos/video_1.mp4", save=True)
print(results)

print("====================")

for box in results[0].boxes:
    print(box)

