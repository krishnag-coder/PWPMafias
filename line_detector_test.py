import cv2
import numpy as np
cap = cv2.VideoCapture(0)
def detect_lines(img):
        blurred = cv2.GaussianBlur(img,(5,5),0)
        gray_img = cv2.cvtColor(blurred,cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_img,50,150)
        lines = cv2.HoughLines(edges,1,np.pi/180,150)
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
while True:
        ret,frame = cap.read()
        detect_lines(frame)   
        cv2.imshow("detected",frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
                break
cap.release()
cv2.destroyAllWindows()
                        
