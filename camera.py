import cv2
camera = cv2.VideoCapture(0)
while True:
	ret,frame = camera.read() 
	cv2.imshow("feed",frame) 
cv2.release()
cv2.DestroyAllWindows()
