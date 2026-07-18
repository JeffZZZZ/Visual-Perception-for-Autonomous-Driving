import cv2
import numpy as np


def color_selection(image):
    # Convert colorspace to HSL
    hsl_image = cv2.cvtColor(image, cv2.COLOR_BGR2HLS)

    # Mask for white lane lines.
    white_lowerb = np.array([0, 200, 0], dtype=np.uint8)
    white_upperb = np.array([255, 255, 255], dtype=np.uint8)
    white_mask = cv2.inRange(hsl_image, white_lowerb, white_upperb)

    # Mask for yellow lane lines.
    yellow_lowerb = np.array([10, 0, 100], dtype=np.uint8)
    yellow_upperb = np.array([40, 255, 255], dtype=np.uint8)
    yellow_mask = cv2.inRange(hsl_image, yellow_lowerb, yellow_upperb)

    # Check if the white mask is empty
    if cv2.countNonZero(white_mask) == 0:
        return True, image

    mask = cv2.bitwise_or(white_mask, yellow_mask)
    masked_image = cv2.bitwise_and(image, image, mask=mask)

    return False, masked_image


def grayscale(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def gaussian_blur(image, kernel_size):
    return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


def canny(image, low_threshold, high_threshold):
    return cv2.Canny(image, low_threshold, high_threshold)


def region_of_interest(img, vertices):
    mask = np.zeros_like(img)

    if len(img.shape) > 2:
        channel_count = img.shape[2]
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255

    cv2.fillPoly(mask, vertices, ignore_mask_color)

    masked_image = cv2.bitwise_and(img, mask)
    return masked_image


def hough_lines(image, rho, theta, threshold, min_line_length, max_line_gap):
    return cv2.HoughLinesP(
        image, rho, theta, threshold, np.array([]), min_line_length, max_line_gap
    )


def draw_lines(image, lines, color=(0, 0, 255), thickness=10):
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(image, (x1, y1), (x2, y2), color, thickness)


def draw_lines2(image, lines, color=(125, 125, 125), thickness=20):
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(image, (x1, y1), (x2, y2), color, thickness)


def draw_lines3(image, lines, color=(0, 255, 0), thickness=30):
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(image, (x1, y1), (x2, y2), color, thickness)


def weighted_img(image_1, alpha, image_2, beta, gamma):
    return cv2.addWeighted(image_1, alpha, image_2, beta, gamma)


def classify_left_right_lines(lines):
    left_lines = []
    right_lines = []

    for line in lines:
        for x1, y1, x2, y2 in line:
            if x2 == x1:
                continue

            slope = (y2 - y1) / (x2 - x1)
            if -0.8 < slope < -0.4:
                left_lines.append(line)
            elif 0.4 < slope < 0.8:
                right_lines.append(line)

    return left_lines, right_lines


def calculate_average_slope(lines):
    slope = 0
    for line in lines:
        for x1, y1, x2, y2 in line:
            slope += (y2 - y1) / (x2 - x1)

    return slope / len(lines) if len(lines) > 0 else None


def extrapolate_lines(lines, y_min, y_max):
    left_lines, right_lines = classify_left_right_lines(lines)  

    extrapolated_lines = []
    if len(left_lines) != 0:
        left_lane_line_slope = calculate_average_slope(left_lines)
        left_lines_mean = np.mean(left_lines, axis=0)
        x1_left = int(
            (y_min - left_lines_mean[0][1]) / left_lane_line_slope
            + left_lines_mean[0][0]
        )
        x2_left = int(
            (y_max - left_lines_mean[0][1]) / left_lane_line_slope
            + left_lines_mean[0][0]
        )
        extrapolated_lines.append([x1_left, y_min, x2_left, y_max])

    if len(right_lines) != 0:
        right_lane_line_slope = calculate_average_slope(right_lines)
        right_lines_mean = np.mean(right_lines, axis=0)
        x1_right = int(
            (y_min - right_lines_mean[0][1]) / right_lane_line_slope
            + right_lines_mean[0][0]
        )
        x2_right = int(
            (y_max - right_lines_mean[0][1]) / right_lane_line_slope
            + right_lines_mean[0][0]
        )
        extrapolated_lines.append([x1_right, y_min, x2_right, y_max])

    return np.array([extrapolated_lines], dtype=np.int32)


def process_image(image, detected=False, mode=1):
    h, w = image.shape[:2]
    vertices = np.array([[
        [int(w / 7), h],
        [int(w / 2 - w / 30), int(h / 2)],
        [int(w / 2 + w / 30), int(h / 2)],
        [int(w *6 / 7), h]
    ]], dtype=np.int32)

    flag, color_selected = color_selection(image)
    if flag:
        return color_selected, vertices

    gray = grayscale(color_selected)
    blurred_gray = gaussian_blur(gray, 3)
    edges = canny(blurred_gray, 50, 150)

    edges = region_of_interest(edges, vertices)
    lines = hough_lines(edges, 1, np.pi / 180.0, 30, 20, 200)

    if lines is None:
        return image, vertices

    line_image = np.zeros_like(image)
    lane_lines = extrapolate_lines(lines, h / 2 + h / 10, h)

    if detected:
        if mode == 1:
            draw_func = draw_lines
        elif mode == 2:
            draw_func = draw_lines3
        else:
            draw_func = draw_lines2
    else:
        draw_func = draw_lines2

    draw_func(line_image, lane_lines)
    return weighted_img(image, 0.8, line_image, 1.0, 0.0), vertices

