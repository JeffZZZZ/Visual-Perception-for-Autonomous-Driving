import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors
from pathlib import Path
from time import perf_counter

# import custom functions from util folder
from util.lane_detection import process_image
from util.brake_detection import detect_brake_lights_within_roi
from util.speed_distance_estimator import estimate_distance_and_speed
from util.day_night_classification import day_night_classification

cwd = Path.cwd()
yolo_model_path = cwd / "model/yolov8n.pt"
brake_model_path = cwd / "model/brake.pt"
damage_model_path = cwd / "model/road_damage.pt"

# define models
yolo_model = YOLO(yolo_model_path)
brake_model = YOLO(brake_model_path)
damage_model = YOLO(damage_model_path)

# get model attributes
yolo_names = yolo_model.model.names
brake_names = brake_model.model.names
damage_names = damage_model.model.names

# define in/out path
input_path = "input.mov"
output_path = "output.avi"

cap = cv2.VideoCapture(input_path)
center_point = (1000, int(cap.get(4)))

assert cap.isOpened(), "Error reading video file"

w, h, fps = (int(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))

result = cv2.VideoWriter(output_path,
                         cv2.VideoWriter_fourcc(*'mp4v'),
                         fps,
                         (w, h))

prev_data = {}

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break
    else:
        start_time = perf_counter()

        # determine it is day or night
        frame = day_night_classification(frame)

        yolo_results = yolo_model.track(frame, persist=True, verbose=False)
        brake_results = brake_model.track(frame, persist=True, verbose=False, classes=[1])  # only track braking cars
        damage_results = damage_model.track(frame, persist=True, verbose=False, conf= 0.1)


        # yolo model and speed and distance estimator
        if yolo_results[0].boxes.id is not None:

            # Extract prediction results
            boxes = yolo_results[0].boxes.xyxy.cpu()
            clss = yolo_results[0].boxes.cls.cpu().tolist()
            track_ids = yolo_results[0].boxes.id.int().cpu().tolist()
            confs = yolo_results[0].boxes.conf.float().cpu().tolist()

            # Annotator Init
            annotator = Annotator(frame, line_width=2)


            for box, cls, track_id, conf in zip(boxes, clss, track_ids, confs):
              if cls != 9:
                label = f'{yolo_names[int(cls)]}'
                annotator.box_label(box, color=colors(int(cls), True), label=label)

                # Call the distance and speed estimation function
                frame, d, v = estimate_distance_and_speed(frame, box, track_id, center_point, fps, prev_data)

        # custom model for brake light detection and brake warning if inside ROI
        if brake_results[0].boxes.id is not None:

            # Extract prediction results
            boxes = brake_results[0].boxes.xyxy.cpu()
            clss = brake_results[0].boxes.cls.cpu().tolist()
            track_ids = brake_results[0].boxes.id.int().cpu().tolist()
            confs = brake_results[0].boxes.conf.float().cpu().tolist()

            # Annotator Init
            annotator = Annotator(frame, line_width=2)
            f, vertices = process_image(frame, detected=False)
            for box, cls, track_id, conf in zip(boxes, clss, track_ids, confs):
                label = f'{brake_names[int(cls)][4:9]} {brake_names[int(cls)][9:]}'
                annotator.box_label(box, color=colors(int(cls), True), label=label)

                # If brake light detected within ROI, show warning
                if detect_brake_lights_within_roi(box, cls, vertices, brake_light_class_id=1):
                    cv2.putText(frame, "Brake Warning!", (700, 50), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)

        # custom model for road damage detection and lane detection
        if damage_results[0].boxes.id is not None:
            label_colors = {
                "Longitudinal Crack": (255, 0, 0),
                "Transverse Crack": (0, 255, 0), 
                "Alligator Crack": (0, 0, 255), 
                "Potholes": (255, 255, 0) 
            }

            # Extract prediction results
            boxes = damage_results[0].boxes.xyxy.cpu()
            clss = damage_results[0].boxes.cls.cpu().tolist()
            track_ids = damage_results[0].boxes.id.int().cpu().tolist()
            confs = damage_results[0].boxes.conf.float().cpu().tolist()

            # Annotator Init
            annotator = Annotator(frame, line_width=2)

            detected_longitudinal_crack = False

            for box, cls, track_id, conf in zip(boxes, clss, track_ids, confs):
                label = f'{damage_names[int(cls)]}'
                color = label_colors.get(label, (255, 255, 255))
                annotator.box_label(box, color=color, label=label)

                if label == "Potholes":
                    detected_longitudinal_crack = True

                # Call the distance and speed estimation function
                frame, d, v = estimate_distance_and_speed(frame, box, track_id, center_point, fps, prev_data)

            if detected_longitudinal_crack:
                frame, vertices = process_image(frame, detected=True, mode=1)
            else:
                frame, vertices = process_image(frame, detected=True, mode=2)
        else:
            frame, vertices = process_image(frame, detected=False)

        result.write(frame)
        cv2.imshow("a", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

result.release()
cap.release()