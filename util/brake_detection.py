import cv2
import numpy as np


def is_within_roi(box, roi_vertices):
    """
    Check if the detected box center is within the specified ROI.
    box: The bounding box [x1, y1, x2, y2].
    roi_vertices: Vertices of the ROI polygon as a NumPy array.
    """
    # Calculate the center of the box
    box_center_x = (box[0] + box[2]) / 2
    box_center_y = (box[1] + box[3]) / 2

    # Convert center coordinates to a tuple of integers
    box_center = (int(box_center_x), int(box_center_y))

    # Use cv2.pointPolygonTest
    result = cv2.pointPolygonTest(roi_vertices, box_center, False)
    return result >= 0


def detect_brake_lights_within_roi(box, cls, roi_vertices, brake_light_class_id):
    """
    Check for brake light detections within the ROI and return True if found.
    results: Detection results from the YOLO model.
    roi_vertices: Vertices of the ROI polygon.
    brake_light_class_id: The class ID for brake lights in your model's output.
    """
    if int(cls) == brake_light_class_id:
        if is_within_roi(box, roi_vertices):
            return True
    return False

