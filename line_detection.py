import cv2
import numpy as np


# Averages the slopes and positions of the detected line segments.
def average_line(lines, height):
    slopes = []
    intercepts = []
    for x1, y1, x2, y2 in lines:
        # Vertical lines cannot be used to calculate a slope.
        if x1 != x2:
            slope = (y2 - y1) / (x2 - x1)
            # Ignore segments that are almost horizontal.
            if abs(slope) >= 0.4:
                slopes.append(slope)
                intercepts.append(y1 - slope * x1)

    # No usable segments were found.
    if not slopes:
        return None

    # Extend the average line from the bottom of the image to the road area.
    slope = np.mean(slopes)
    intercept = np.mean(intercepts)
    top_y = int(height * 0.6)
    bottom_y = height - 1
    top_x = int((top_y - intercept) / slope)
    bottom_x = int((bottom_y - intercept) / slope)
    return (bottom_x, bottom_y), (top_x, top_y)


def detect_lanes(img):
    # Get the image dimensions and find its edges.
    height, width = img.shape[:2]
    gray = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)

    # Limit detection to the lower part of the image where the road is.
    mask = np.zeros_like(edges)
    region = np.array([[(0, height - 1), (int(width * 0.42), int(height * 0.6)), (int(width * 0.58), int(height * 0.6)), (width - 1, height - 1)]], dtype=np.int32)
    cv2.fillPoly(mask, region, 255)
    edges = cv2.bitwise_and(edges, mask)

    # Find straight line segments inside the road area.
    segments = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30, minLineLength=max(20, height // 20), maxLineGap=max(15, height // 25))

    # Separate left and right lane segments using their slopes.
    left = []
    right = []
    if segments is not None:
        for segment in segments:
            x1, y1, x2, y2 = segment[0]
            if x1 == x2:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope < -0.4:
                left.append((x1, y1, x2, y2))
            elif slope > 0.4:
                right.append((x1, y1, x2, y2))

    # Estimate the full lane boundaries from the detected segments.
    left_line = average_line(left, height)
    right_line = average_line(right, height)

    # Draw the lane boundaries in green.
    if left_line:
        cv2.line(img, left_line[0], left_line[1], (0, 255, 0), 3)
    if right_line:
        cv2.line(img, right_line[0], right_line[1], (0, 255, 0), 3)

    # Draw a red center line when both lane boundaries are visible.
    if left_line and right_line:
        bottom_x = (left_line[0][0] + right_line[0][0]) // 2
        top_x = (left_line[1][0] + right_line[1][0]) // 2
        cv2.line(img, (bottom_x, height - 1), (top_x, int(height * 0.6)), (0, 0, 255), 3)

    # Return the image with the detected lines drawn on it.
    return img


def main():
    # Open the default camera and show each processed frame.
    cap = cv2.VideoCapture(0)
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Lane detection", detect_lanes(frame))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # Release the camera and close the display window.
    cap.release()
    cv2.destroyAllWindows()


# Start the camera loop when this file is run directly.
if __name__ == "__main__":
    main()