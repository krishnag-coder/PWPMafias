import cv2
import numpy as np


def _average_lane_line(lines, image_height):
    weighted_slopes = []
    weighted_intercepts = []
    weights = []

    for x1, y1, x2, y2 in lines:
        if x1 == x2:
            continue

        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.4 or abs(slope) > 2.5:
            continue

        intercept = y1 - slope * x1
        weight = np.hypot(x2 - x1, y2 - y1)
        weighted_slopes.append(slope * weight)
        weighted_intercepts.append(intercept * weight)
        weights.append(weight)

    if not weighted_slopes:
        return None

    total_weight = sum(weights)
    slope = sum(weighted_slopes) / total_weight
    intercept = sum(weighted_intercepts) / total_weight

    top_y = int(image_height * 0.6)
    bottom_y = image_height - 1
    top_x = int((top_y - intercept) / slope)
    bottom_x = int((bottom_y - intercept) / slope)
    return (bottom_x, bottom_y), (top_x, top_y)


def detect_lanes(img):
    height, width = img.shape[:2]
    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    gray_img = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray_img, 50, 150)

    mask = np.zeros_like(edges)
    region = np.array([[(0, height - 1), (int(width * 0.42), int(height * 0.6)), (int(width * 0.58), int(height * 0.6)), (width - 1, height - 1)]], dtype=np.int32)
    cv2.fillPoly(mask, region, 255)
    edges = cv2.bitwise_and(edges, mask)

    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=max(20, height // 20), maxLineGap=max(15, height // 25))

    left_segments = []
    right_segments = []
    if segments is not None:
        for segment in segments:
            x1, y1, x2, y2 = segment[0]
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope < -0.4:
                left_segments.append((x1, y1, x2, y2))
            elif slope > 0.4:
                right_segments.append((x1, y1, x2, y2))

    left_line = _average_lane_line(left_segments, height)
    right_line = _average_lane_line(right_segments, height)

    if left_line is not None:
        cv2.line(img, left_line[0], left_line[1], (0, 255, 0), 3)
    if right_line is not None:
        cv2.line(img, right_line[0], right_line[1], (0, 255, 0), 3)

    if left_line is not None and right_line is not None:
        bottom_x = (left_line[0][0] + right_line[0][0]) // 2
        top_x = (left_line[1][0] + right_line[1][0]) // 2
        cv2.line(img, (bottom_x, left_line[0][1]), (top_x, left_line[1][1]), (0, 0, 255), 3)

    return img


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open camera 0")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow("Lane detection", detect_lanes(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()