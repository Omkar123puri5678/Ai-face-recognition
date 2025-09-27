import cv2

print("Attempting to open webcam...")

# Try to access the default camera (index 0)
cap = cv2.VideoCapture(0)

# Check if the camera opened successfully
if not cap.isOpened():
    print("--- FATAL ERROR ---")
    print("Cannot open webcam. It might be in use by another app, disabled, or drivers are missing.")
else:
    print("Webcam opened successfully! Displaying feed.")
    print("Press 'q' in the video window to close it.")

    # Loop forever to show the camera feed
    while True:
        # Read one frame from the camera
        ret, frame = cap.read()

        # If the frame was not read correctly, break the loop
        if not ret:
            print("Error: Can't receive frame from camera. Exiting.")
            break

        # Display the frame in a window named "Camera Test"
        cv2.imshow('Camera Test', frame)

        # Wait for the 'q' key to be pressed to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Release the camera and close all windows
print("Shutting down.")
cap.release()
cv2.destroyAllWindows()
