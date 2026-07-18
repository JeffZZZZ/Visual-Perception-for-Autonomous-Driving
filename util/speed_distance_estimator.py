import cv2
import numpy as np
from ultralytics.utils.plotting import colors, Annotator
from time import perf_counter

def estimate_distance_and_speed(frame, box, track_id, center_point, fps, prev_data):
    """
    Estimate distance and speed of an object based on its detection box and frame's center point.

    Parameters:
    - frame: The video frame.
    - box: The detection box [x1, y1, x2, y2].
    - center_point: A tuple representing the center point (x, y) of the frame or ROI.
    - start_time: Timestamp marking the start of processing for the current frame.

    Returns:
    - frame: The annotated frame with distance and speed text.
    - d: Estimated distance to the object.
    - v: Estimated speed of the object.
    """
    frame_interval = 1 / fps
    x_middle = float((box[0] + box[2]) / 2)
    y_middle = float((box[1] + box[3]) / 2)
    box_width_px = box[2] - box[0]

    scale = 1.8 / box_width_px
    distance = float(np.sqrt(((center_point[0] - x_middle) ** 2) + ((center_point[1] - y_middle) ** 2)) * scale)
    d = np.round(distance, 2)

    # Calculate speed (assuming distance unit per second, adjust as necessary)
    prev_entry = prev_data.get(track_id, (distance, 0))
    prev_distance, _ = prev_entry
    distance_diff = distance - prev_distance  # distance difference between two frames
    v = float((distance_diff / frame_interval) * 3.6)
    v = np.round(v, 2)

    prev_data[track_id] = (distance, 0)  # update

    # Annotate frame
    annotator = Annotator(frame, line_width=2)
    text = f'D: {d}m, V: {v}km/h'
    annotator.box_label(box,  color=colors(int(track_id)))
    annotator.visioneye(box, center_point)
    cv2.putText(frame ,(text) , (int(box[0]-22) , int(box[1]-30)) , 0 , 0.5 ,color=colors(int(track_id)) ,thickness= 2, lineType=cv2.LINE_AA )

    return frame, d, v