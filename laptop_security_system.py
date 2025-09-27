import cv2
import numpy as np
import time

# --- Password Protection ---
# Simple password check to start the system.
password = "admin"
entry = input("Enter password to start security system: ")

if entry != password:
    print("ACCESS DENIED.")
    exit()

print("ACCESS GRANTED. Initializing system...")

# --- Load the AI Model (YOLO) ---
# This is where we load the "brain" of our AI.
# It needs the weights, config, and names files you downloaded.
try:
    net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
    classes = []
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
    colors = np.random.uniform(0, 255, size=(len(classes), 3))
    print("AI model loaded successfully.")
except FileNotFoundError:
    print("\n--- ERROR ---")
    print("Model files not found. Make sure 'yolov3-tiny.weights', 'yolov3-tiny.cfg', and 'coco.names' are in the same folder as this script.")
    exit()

# --- Initialize Webcam ---
# cv2.VideoCapture(0) accesses the default webcam.
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Webcam activated. Security feed is live.")
print("Press 'q' on the video window to quit.")

# --- Motion Detection Setup ---
# We will compare the current frame to the previous one to detect movement.
background_frame = None

# --- Main Security Loop ---
# The program will run this loop forever until you quit.
while True:
    # Read a new frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break

    height, width, channels = frame.shape

    # --- Motion Detection Logic ---
    motion_detected = False
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_frame = cv2.GaussianBlur(gray_frame, (21, 21), 0)

    if background_frame is None:
        background_frame = gray_frame
        continue

    # Calculate the difference between the background and the current frame
    frame_delta = cv2.absdiff(background_frame, gray_frame)
    thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
    thresh = cv2.dilate(thresh, None, iterations=2)
    
    # Find contours (areas of movement)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for contour in contours:
        # If the contour is too small, ignore it (avoids noise)
        if cv2.contourArea(contour) < 1000:
            continue
        motion_detected = True
        (x, y, w, h) = cv2.boundingRect(contour)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2) # Green box for motion

    # --- AI Object Detection Logic ---
    # Prepare the image for the AI model
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Process the AI's findings
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            # We only care about objects with > 50% confidence
            if confidence > 0.5:
                # Calculate the coordinates for the bounding box
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Draw boxes and labels on the frame
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    font = cv2.FONT_HERSHEY_PLAIN
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            color = colors[class_ids[i]]
            confidence_score = confidences[i] * 100
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{label} {confidence_score:.2f}%", (x, y + 30), font, 2, color, 2)
            
    # --- Display Status on Screen ---
    status_text = "STATUS: MOTION DETECTED" if motion_detected else "STATUS: SECURE"
    status_color = (0, 0, 255) if motion_detected else (0, 255, 0)
    cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, status_color, 2, cv2.LINE_AA)


    # --- Show the final video feed ---
    # A window will pop up showing your webcam feed with all the drawings.
    cv2.imshow("AI Security System", frame)

    # --- Exit Condition ---
    # If you press the 'q' key, the loop breaks.
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- Cleanup ---
# Releases the webcam and closes all windows.
print("Shutting down system.")
cap.release()
cv2.destroyAllWindows()
