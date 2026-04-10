import cv2
import numpy as np

cap = cv2.VideoCapture(0)


## green
green_cx = 0
green_cy = 0

##blue
blue_cx = 0
blue_cy = 0

prev_frame = None
prev_cx = 0
prev_cy = 0
points= []
def get_biggest_contour(contours):
    biggest_contours = None
    max_area = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 300:
            continue
        
        if area > max_area:
            max_area = area
            biggest_contours = contour

    return biggest_contours 

while True:
    ret,o_frame = cap.read()
    if not ret:
        print("failed to get frame")
        break

    o_frame = cv2.flip(o_frame,1)
    o_frame = cv2.GaussianBlur(o_frame,(5,5),0)
    # h,w,_  = o_frame.shape
    # x1,y1 =  0,150
    # x2,y2 = w, h
    # frame = o_frame[y1:y2,x1:x2]
    frame = o_frame
    
    # frame = o_frame
    hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)

    if prev_frame is None:
        prev_frame = hsv
    

    
    
    lower_green = np.array([35, 50, 50])
    upper_green = np.array([85, 255, 255])

    lower_blue = np.array([100, 30, 50])
    upper_blue = np.array([140, 255, 255])


    green_mask = cv2.inRange(hsv,lower_green,upper_green)
    blue_mask = cv2.inRange(hsv, lower_blue , upper_blue)
    
    kernel = np.ones((5,5),np.uint8)
    green_mask = cv2.morphologyEx(green_mask,cv2.MORPH_OPEN,kernel)
    green_mask = cv2.morphologyEx(green_mask,cv2.MORPH_DILATE,kernel)
    blue_mask = cv2.morphologyEx(blue_mask,cv2.MORPH_OPEN,kernel)
    blue_mask = cv2.morphologyEx(blue_mask , cv2.MORPH_DILATE,kernel)
    green_region = cv2.bitwise_and(frame,frame,mask=green_mask)
    blue_region = cv2.bitwise_and(frame, frame , mask = blue_mask)


    green_contours,_ = cv2.findContours(green_mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    blue_contours,_ = cv2.findContours(blue_mask , cv2.RETR_EXTERNAL , cv2.CHAIN_APPROX_SIMPLE)



    biggest_green_contour = get_biggest_contour(green_contours)
    biggest_blue_contour = get_biggest_contour(blue_contours)

    

    if biggest_green_contour is not None:
        green_approx = cv2.approxPolyDP(biggest_green_contour , 0.03*cv2.arcLength(biggest_green_contour, True),True)
        cv2.drawContours(frame , [green_approx], -1 , (0,255,0),4)
        x,y,w,h = cv2.boundingRect(biggest_green_contour)
        green_cx= x + w//2
        green_cy = y + h//2
        cv2.putText(frame , "Green",(green_cx,green_cy-3) ,cv2.FONT_HERSHEY_COMPLEX,1,(0,255,0),4)
        cv2.circle(frame,(green_cx,green_cy),3,(0,255,0),2)
    if biggest_blue_contour is not None:
        blue_approx = cv2.approxPolyDP(biggest_blue_contour , 0.03*cv2.arcLength(biggest_blue_contour, True),True)
        cv2.drawContours(frame , [blue_approx] , -1 , (255,0,0),4)
        x,y,w,h = cv2.boundingRect(biggest_blue_contour)
        blue_cx= x + w//2
        blue_cy = y + h//2
        cv2.putText(frame , "Blue",(blue_cx,blue_cy-3),cv2.FONT_HERSHEY_COMPLEX,1,(255,0,0),4)
        cv2.circle(frame,(blue_cx,blue_cy),3,(255,0,0),2)        


    prev_frame = hsv
    

    if biggest_green_contour is  not None :
        points.append([[green_cx,green_cy],[prev_cx,prev_cy]])
        prev_cx = green_cx
        prev_cy = green_cy
    if len(points) >200:
        points.pop(0)
    for point in points:
        cx = point[0][0]
        cy = point[0][1]

        p_cx = point[1][0]
        p_cy = point[1][1]
        if [p_cx,p_cy] ==[0,0]:
            continue

        cv2.line(frame,(p_cx,p_cy),(cx,cy),(0,255,0),10)
    
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
    cv2.imshow("video",frame)
    # cv2.imshow("blue",blue_mask)
    # cv2.imshow("green",green_mask)
    
    

cap.release()
cv2.destroyAllWindows()