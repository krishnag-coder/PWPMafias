lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)

# 4. Draw detected lines
if lines is not None:
  for rho_theta in lines:
    rho, theta = rho_theta[0]
    a = np.cos(theta)
    b = np.sin(theta)
    x0 = a * rho
    y0 = b * rho
    # Extend the line long enough across the image
    x1 = int(x0 + 1000 * (-b))
    y1 = int(y0 + 1000 * (a))
    x2 = int(x0 - 1000 * (-b))
    y2 = int(y0 - 1000 * (a))
    cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
