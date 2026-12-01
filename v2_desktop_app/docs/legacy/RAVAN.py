import os
import sys
import glob
import time
import RPi.GPIO as GPIO

import cv2
import numpy as np
from ultralytics import YOLO

#import trigger

import serial
import time
GPIO.setmode(GPIO.BCM)
GPIO.setup(27, GPIO.OUT)
servo = GPIO.PWM(27, 50)  # 50Hz PWM
servo.start(0)

# For center position tracking
last_position_time = time.time()
last_cx, last_cy = None, None

ser=serial.Serial('/dev/ttyUSB1',115200,timeout=1.0)
time.sleep(3)
ser.reset_input_buffer()
print("serial ok")
angle=100
angley=80
previous_angle=None
previous_angley=None
#classname=None
counter=0
idle_direction=1
# Default values (for running directly in Thonny)
model_path = 'my_model3_ncnn_model'  # Path to your YOLO model
img_source = 'usb0'  # Source set to usb0 for camera input1
min_thresh = 0.5  # Default threshold
#user_res = '640x480'  # Default resolution for display
dispW, dispH = 1280,720
user_res = '1280x720'  #
record = False  # Default set to not record
classNames = ["Friend", "Foe"]

# Check if model file exists and is valid
if not os.path.exists(model_path):
    print('ERROR: Model path is invalid or model was not found. Make sure the model filename was entered correctly.')
    sys.exit(0)

# Load the model into memory and get label map
model = YOLO(model_path, task='detect')
labels = model.names

# Parse input to determine if image source is a file, folder, video, or USB camera
img_ext_list = ['.jpg', '.JPG', '.jpeg', '.JPEG', '.png', '.PNG', '.bmp', '.BMP']
vid_ext_list = ['.avi', '.mov', '.mp4', '.mkv', '.wmv']

if os.path.isdir(img_source):
    source_type = 'folder'
elif os.path.isfile(img_source):
    _, ext = os.path.splitext(img_source)
    if ext in img_ext_list:
        source_type = 'image'
    elif ext in vid_ext_list:
        source_type = 'video'
    else:
        print(f'File extension {ext} is not supported.')
        sys.exit(0)
elif 'usb' in img_source:
    source_type = 'usb'
    usb_idx = int(img_source[3:])
elif 'picamera' in img_source:
    source_type = 'picamera'
    picam_idx = int(img_source[8:])
else:
    print(f'Input {img_source} is invalid. Please try again.')
    sys.exit(0)

# Parse user-specified display resolution
resize = False
if user_res:
    resize = True
    resW, resH = int(user_res.split('x')[0]), int(user_res.split('x')[1])

# Set up video recording if enabled
if record:
    if source_type not in ['video', 'usb']:
        print('Recording only works for video and camera sources. Please try again.')
        sys.exit(0)
    if not user_res:
        print('Please specify resolution to record video at.')
        sys.exit(0)
    record_name = 'demo1.avi'
    record_fps = 30
    recorder = cv2.VideoWriter(record_name, cv2.VideoWriter_fourcc(*'MJPG'), record_fps, (resW, resH))

# Initialize the image source
if source_type == 'image':
    imgs_list = [img_source]
elif source_type == 'folder':
    imgs_list = []
    filelist = glob.glob(img_source + '/*')
    for file in filelist:
        _, file_ext = os.path.splitext(file)
        if file_ext in img_ext_list:
            imgs_list.append(file)
elif source_type == 'video' or source_type == 'usb':
    if source_type == 'video':
        cap_arg = img_source
    elif source_type == 'usb':
        cap_arg = usb_idx
    cap = cv2.VideoCapture(cap_arg)

    # Set camera or video resolution if specified by the user
    if user_res:
        ret = cap.set(3, resW)
        ret = cap.set(4, resH)

elif source_type == 'picamera':
    from picamera2 import Picamera2
    cap = Picamera2()
    cap.configure(cap.create_video_configuration(main={"format": 'XRGB8888', "size": (resW, resH)}))
    cap.start()

# Set bounding box colors (using the Tableau 10 color scheme)
bbox_colors = [(164, 120, 87), (68, 148, 228), (93, 97, 209), (178, 182, 133), (88, 159, 106),
               (96, 202, 231), (159, 124, 168), (169, 162, 241), (98, 118, 150), (172, 176, 184)]

# Initialize control and status variables
avg_frame_rate = 0
frame_rate_buffer = []
fps_avg_len = 200
img_count = 0

# Start inference loop
while True:

    t_start = time.perf_counter()

    # Load frame from image source
    if source_type == 'image' or source_type == 'folder':  # If source is an image or folder, load image
        if img_count >= len(imgs_list):
            print('All images have been processed. Exiting program.')
            sys.exit(0)
        img_filename = imgs_list[img_count]
        frame = cv2.imread(img_filename)
        img_count += 1

    elif source_type == 'video':  # If source is a video, load next frame
        ret, frame = cap.read()
        if not ret:
            print('Reached end of the video file. Exiting program.')
            break

    elif source_type == 'usb':  # If source is USB camera, grab frame from camera
        ret, frame = cap.read()
        if (frame is None) or (not ret):
            print('Unable to read frames from the camera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    elif source_type == 'picamera':  # If source is Picamera, grab frame from camera
        frame_bgra = cap.capture_array()
        frame = cv2.cvtColor(np.copy(frame_bgra), cv2.COLOR_BGRA2BGR)
        if frame is None:
            print('Unable to read frames from the Picamera. This indicates the camera is disconnected or not working. Exiting program.')
            break

    # Resize the frame to desired resolution
    if resize:
        frame = cv2.resize(frame, (resW, resH))

    # Run inference on the frame
    results = model(frame, verbose=False)

    # Extract results
    detections = results[0].boxes

    # Initialize object count
    object_count = 0

    # Process each detection
    for i in range(len(detections)):
        # Get bounding box coordinates
        xyxy_tensor = detections[i].xyxy.cpu()
        xyxy = xyxy_tensor.numpy().squeeze()
        xmin, ymin, xmax, ymax = xyxy.astype(int)
        cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2

        # Get class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]

        # Get confidence score
        conf = detections[i].conf.item()

        # Process based on classname and confidence
        if classname == "Foe" and conf > min_thresh:
            print(1)  # Print '1' if a "Foe" is detected with high confidence

        if classname == "Friendly" and conf > min_thresh:
            print(0)  # Print '0' if a "Friendly" is detected with high confidence

    # Draw bounding box, label, and handle servo logic...
        if classname == "Foe" and conf > min_thresh:
            cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2
             # Check for center point stability
            if last_cx is not None and last_cy is not None:
                if abs(cx - last_cx) < 5 and abs(cy - last_cy) < 5:
                    if time.time() - last_position_time > 2:
                        print("Center fixed for >3s. Triggering servo.")
                        angles = [10, 100, 90, 45, 10]
                        for angle in angles:
                            duty = angle / 18 + 2.5  # Convert angle to duty cycle
                            servo.ChangeDutyCycle(duty)  # Change the servo position
                            time.sleep(1)  # Wait for 1 second (or adjust based on desired speed)
                        servo.ChangeDutyCycle(0)
                        last_position_time = time.time()  # Reset after sweep
                else:
                    last_position_time = time.time()
        else:
            last_position_time = time.time()

        last_cx, last_cy = cx, cy

        # Get bounding box coordinates
        xyxy_tensor = detections[i].xyxy.cpu()
        xyxy = xyxy_tensor.numpy().squeeze()
        xmin, ymin, xmax, ymax = xyxy.astype(int)
        cx, cy = (xmin + xmax) // 2, (ymin + ymax) // 2

        # Get class ID and name
        classidx = int(detections[i].cls.item())
        classname = labels[classidx]

        # Get confidence score
        conf = detections[i].conf.item()

        # Print 1 if "foe" is detected
        if classname == "Foe" and conf > min_thresh:
            print(1)  # Print '1' in the command window if a "foe" is detected

        if classname == "Friendly" and conf > min_thresh:
            print(0)

        # Draw bounding box and label
        if conf > min_thresh:
            color = bbox_colors[classidx % 10]
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

            label = f'{classname}: {int(conf * 100)}%'
            labelSize, baseLine = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            label_ymin = max(ymin, labelSize[1] + 10)
            cv2.rectangle(frame, (xmin, label_ymin - labelSize[1] - 10),
                          (xmin + labelSize[0], label_ymin + baseLine - 10), color, cv2.FILLED)
            cv2.putText(frame, label, (xmin, label_ymin - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.circle(frame, (cx, cy), 3, (0, 0, 255), -1)
            #angle=45
            if classname == "Foe" and conf > min_thresh:            
                error = (xmin+xmax)/2-(dispW/2)
                #error = cx - (resW // 2)
               # errory = cy + (resH // 2)
                errory = (ymin+ymax/2)-(dispH/2)
                if abs(error)>35:
                    angle=angle-error/200
                if abs(errory)>35:
                    angley=angley+errory/200
                    angley2=180-angley
                print(angley,angley2)
                if angle>180:
                    angle=180
                if angle<0:
                    angle=0
                if angley>155:
                    angley=155
                    angley2=180-angley
                if angley<25:
                    angley=25
                    angley2=180-angley
                    #c=str(angle)
                ang="1"+str(angle)+"\a"
                ser.write(ang.encode('utf-8'))
                while ser.in_waiting<= 0:
                    time.sleep(0.01)
                response=ser.readline().decode('utf-8').rstrip()
                print("done")
               
               
                angy="2"+str(angley)+"\a"
                ser.write(angy.encode('utf-8'))
                while ser.in_waiting<=0:
                    time.sleep(0.01)
                response=ser.readline().decode('utf-8').rstrip()
               
               
                angy2="3"+str(angley2)+"\a"
                ser.write(angy2.encode('utf-8'))
                while ser.in_waiting<=0:
                    time.sleep(0.01)
                response=ser.readline().decode('utf-8').rstrip()
           
           
               
               
                   
                   
#                 if previous_angle==int(angle) and previous_angley==int(angley):
#                     counter=counter+1
#                     print(counter)
#                     if counter==15:
#                         i=0
#                         while i<2:
#                             time.sleep(1)
#                             trigang="4"+str(180)+"\a"
#                             ser.write(trigang.encode('utf-8'))
#                             while ser.in_waiting<=0:
#                                 time.sleep(0.01)
#                             response=ser.readline().decode('utf-8').rstrip()
#                        
#                            
#                             trigang="4"+str(0)+"\a"
#                             ser.write(trigang.encode('utf-8'))
#                             while ser.in_waiting<=0:
#                                 time.sleep(0.01)
#                             response=ser.readline().decode('utf-8').rstrip()
#                             i=i+1
#                             time.sleep(1)
#                         trigang="4"+str(180)+"\a"
#                         ser.write(trigang.encode('utf-8'))
#                         while ser.in_waiting<=0:
#                             time.sleep(0.01)
#                         response=ser.readline().decode('utf-8').rstrip()
#                         counter=0
#                 else:
#                     counter=0
#                 previous_angle,previous_angley = int(angle),int(angley)
              #  if abs(error)<10 and abs(errory)<10:
                #    trigger.trig()

            object_count += 1
           
       
    # Display FPS and object count
    cv2.putText(frame, f'FPS: {avg_frame_rate:0.2f}', (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
    cv2.putText(frame, f'Number of objects: {object_count}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
    cv2.imshow('YOLO detection results', frame)

    if record:
        recorder.write(frame)

    # Wait for key press
    key = cv2.waitKey(5)

    if key == ord('q') or key == ord('Q'):
        break
    elif key == ord('s') or key == ord('S'):
        cv2.waitKey()
    elif key == ord('p') or key == ord('P'):
        cv2.imwrite('capture.png', frame)

    # Calculate FPS
    t_stop = time.perf_counter()
    frame_rate_calc = float(1 / (t_stop - t_start))

    if len(frame_rate_buffer) >= fps_avg_len:
        temp = frame_rate_buffer.pop(0)
        frame_rate_buffer.append(frame_rate_calc)
    else:
        frame_rate_buffer.append(frame_rate_calc)

    avg_frame_rate = np.mean(frame_rate_buffer)

# Cleanup
print(f'Average pipeline FPS: {avg_frame_rate:.2f}')
if source_type == 'video' or source_type == 'us b':
    cap.release()
elif source_type == 'picamera':
    cap.stop()

cv2.destroyAllWindows()