import cv2
import numpy as np
import time
import tkinter as tk
from tkinter import simpledialog, scrolledtext
from PIL import Image, ImageTk

# --- Main Application Class ---
class SecurityApp:
    def __init__(self, window, window_title):
        self.window = window
        self.window.title(window_title)

        # --- Password Protection ---
        self.password = "admin"
        self.authenticated = self.check_password()
        if not self.authenticated:
            self.window.destroy()
            return

        # --- Initialize Webcam ---
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print("Error: Could not open webcam.")
            return
        
        # --- Create GUI Elements ---
        main_frame = tk.Frame(self.window)
        main_frame.pack(padx=10, pady=10)

        self.video_label = tk.Label(main_frame)
        self.video_label.pack(side=tk.LEFT)

        self.log_text = scrolledtext.ScrolledText(main_frame, width=40, height=30, wrap=tk.WORD, font=("Helvetica", 9))
        self.log_text.pack(side=tk.RIGHT, padx=10)

        self.btn_quit = tk.Button(window, text="Shutdown System", width=20, command=self.close)
        self.btn_quit.pack(pady=10)

        self.log_message("ACCESS GRANTED. Initializing system...")

        # --- Load AI Model ---
        self.load_object_detection_model()

        # --- Main Loop Variables ---
        self.frame_count = 0
        self.last_boxes = []
        self.last_confidences = []
        self.last_class_ids = []
        
        # Start the video loop
        self.update()

        self.window.mainloop()

    def check_password(self):
        # Hide the main window while the password dialog is open
        self.window.withdraw() 
        entry = simpledialog.askstring("Password", "Enter password to start security system:", show='*')
        # Show the main window again after the dialog is closed
        self.window.deiconify() 
        if entry == self.password:
            return True
        else:
            print("ACCESS DENIED.")
            return False

    def log_message(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END)

    def load_object_detection_model(self):
        self.log_message("Loading AI model for object detection...")
        try:
            self.net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
            self.classes = [line.strip() for line in open("coco.names", "r").readlines()]
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
            self.colors = np.random.uniform(0, 255, size=(len(self.classes), 3))
            self.log_message("AI model loaded successfully.")
            self.log_message("Security feed is live.")
        except Exception as e:
            self.log_message(f"ERROR: Could not load model files. {e}")
            self.close()

    def update(self):
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
            # Optimization: Only process every 5th frame
            if self.frame_count % 5 == 0:
                self.process_frame_for_objects(frame)
            
            # Draw the last known boxes on every frame for smoothness
            self.draw_object_boxes(frame)

            # Convert frame for display in Tkinter
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.video_label.config(image=self.photo)

        self.window.after(15, self.update)

    def process_frame_for_objects(self, frame):
        height, width, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outs = self.net.forward(self.output_layers)

        # Reset lists for new detection
        boxes, confidences, class_ids = [], [], []

        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.5:
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
                    # Log the detected object
                    self.log_message(f"Detected: {self.classes[class_id]}")

        # Store the latest detections
        self.last_boxes = boxes
        self.last_confidences = confidences
        self.last_class_ids = class_ids

    def draw_object_boxes(self, frame):
        indexes = cv2.dnn.NMSBoxes(self.last_boxes, self.last_confidences, 0.5, 0.4)
        font = cv2.FONT_HERSHEY_PLAIN
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = self.last_boxes[i]
                label = str(self.classes[self.last_class_ids[i]])
                color = self.colors[self.last_class_ids[i]]
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, y + 30), font, 2, color, 2)

    def close(self):
        self.log_message("Shutting down system.")
        if self.cap.isOpened():
            self.cap.release()
        self.window.destroy()

# --- Create the window and run the app ---
if __name__ == "__main__":
    root = tk.Tk()
    app = SecurityApp(root, "AI Security System")



