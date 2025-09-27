import cv2
import numpy as np
import time
import face_recognition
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
        # Main container
        main_frame = tk.Frame(self.window)
        main_frame.pack(padx=10, pady=10)

        # Video feed label
        self.video_label = tk.Label(main_frame)
        self.video_label.pack(side=tk.LEFT)

        # Log text box
        self.log_text = scrolledtext.ScrolledText(main_frame, width=40, height=30, wrap=tk.WORD, font=("Helvetica", 9))
        self.log_text.pack(side=tk.RIGHT, padx=10)

        # Quit button
        self.btn_quit = tk.Button(window, text="Shutdown System", width=20, command=self.close)
        self.btn_quit.pack(pady=10)

        self.log_message("ACCESS GRANTED. Initializing system...")

        # --- Load AI Models ---
        self.load_models()

        # --- Main Loop Variables ---
        self.frame_count = 0
        self.face_locations = []
        self.face_names = []
        
        # Start the video loop
        self.update()

        self.window.mainloop()

    def check_password(self):
        entry = simpledialog.askstring("Password", "Enter password to start security system:", show='*')
        if entry == self.password:
            return True
        else:
            print("ACCESS DENIED.")
            return False

    def log_message(self, msg):
        timestamp = time.strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{timestamp}] {msg}\n")
        self.log_text.see(tk.END) # Auto-scroll to the bottom

    def load_models(self):
        self.log_message("Loading AI models...")
        try:
            # Object Detection (YOLO)
            self.net = cv2.dnn.readNet("yolov3-tiny.weights", "yolov3-tiny.cfg")
            self.classes = [line.strip() for line in open("coco.names", "r").readlines()]
            layer_names = self.net.getLayerNames()
            self.output_layers = [layer_names[i - 1] for i in self.net.getUnconnectedOutLayers()]
            
            # Facial Recognition
            omkar_image = face_recognition.load_image_file("omkar.jpg")
            omkar_face_encoding = face_recognition.face_encodings(omkar_image)[0]
            self.known_face_encodings = [omkar_face_encoding]
            self.known_face_names = ["Omkar - Authorized"]
            
            self.log_message("AI models loaded successfully.")
            self.log_message("Security feed is live.")
        except Exception as e:
            self.log_message(f"ERROR: Could not load models. {e}")
            self.close()

    def update(self):
        ret, frame = self.cap.read()
        if ret:
            self.frame_count += 1
            if self.frame_count % 5 == 0:
                self.process_frame(frame)
            
            # Draw facial recognition boxes on every frame
            self.draw_face_boxes(frame)

            # Convert frame for display in Tkinter
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            self.video_label.config(image=self.photo)

        # Repeat the update loop
        self.window.after(15, self.update)

    def process_frame(self, frame):
        # Resize for faster processing
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = small_frame[:, :, ::-1]

        # Find all faces
        self.face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, self.face_locations)

        self.face_names = []
        for face_encoding in face_encodings:
            matches = face_recognition.compare_faces(self.known_face_encodings, face_encoding)
            name = "Unknown Person"
            if True in matches:
                first_match_index = matches.index(True)
                name = self.known_face_names[first_match_index]
                self.log_message("Authorized person detected.")
            else:
                self.log_message("WARNING: Unknown Person detected!")
            self.face_names.append(name)

    def draw_face_boxes(self, frame):
        for (top, right, bottom, left), name in zip(self.face_locations, self.face_names):
            top, right, bottom, left = top*4, right*4, bottom*4, left*4
            box_color = (0, 0, 255) # Red for Unknown
            if "Authorized" in name:
                box_color = (0, 255, 0) # Green for Authorized
            
            cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

    def close(self):
        self.log_message("Shutting down system.")
        if self.cap.isOpened():
            self.cap.release()
        self.window.destroy()

# --- Create the window and run the app ---
if __name__ == "__main__":
    SecurityApp(tk.Tk(), "AI Security System")