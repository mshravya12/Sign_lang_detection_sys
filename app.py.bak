import time
import threading
from pathlib import Path
from collections import deque, Counter

import customtkinter as ctk
import cv2
import mediapipe as mp
import numpy as np
import joblib
import pyttsx3
from PIL import Image
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from feature_extraction import extract_84_features_corrected, compute_features

BASE = Path(__file__).resolve().parent
bundle = joblib.load(BASE / 'models' / 'deployment_bundle.pkl')
model = bundle['model']
encoder = bundle['label_encoder']
indices = np.asarray(bundle['feature_indices'], dtype=int)
threshold = float(bundle['confidence_threshold'])
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(BASE / 'models' / 'hand_landmarker.task')),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    min_tracking_confidence=0.3,
)
CONNECTIONS = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(5,9),(9,10),(10,11),(11,12),(9,13),(13,14),(14,15),(15,16),(13,17),(17,18),(18,19),(19,20),(0,17)]
ctk.set_appearance_mode('dark')
ctk.set_default_color_theme('blue')

class ISLApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title('SignBridge - Real-Time ISL Recognition')
        self.geometry(f'{min(1100, self.winfo_screenwidth()-60)}x{min(700, self.winfo_screenheight()-100)}')
        self.minsize(720, 480)
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.cap = None
        self.running = False
        self.after_id = None
        self.last_timestamp = -1
        self.history = deque(maxlen=10)
        self.current_letter = ''
        self.recognized_text = ''
        self.hold_duration = 1.0
        self.release_duration = 0.5
        self.speaking = False
        self.reset_capture()
        self.build_ui()
        self.protocol('WM_DELETE_WINDOW', self.close_app)

    def reset_capture(self):
        self.stable_letter = ''
        self.stable_since = None
        self.last_added_letter = ''
        self.no_hand_since = None

    def build_ui(self):
        ctk.CTkLabel(self, text='SignBridge', font=('Arial', 32, 'bold')).pack(pady=(12, 0))
        ctk.CTkLabel(self, text='Real-Time Indian Sign Language Recognition').pack(pady=(0, 10))
        panel = ctk.CTkFrame(self)
        # Pack the expanding camera panel after the fixed text section.
        panel.grid_columnconfigure(0, weight=3)
        panel.grid_columnconfigure(1, weight=2)
        panel.grid_rowconfigure(0, weight=1)
        left = ctk.CTkFrame(panel)
        left.grid(row=0, column=0, sticky='nsew', padx=8, pady=8)
        right = ctk.CTkFrame(panel)
        right.grid(row=0, column=1, sticky='nsew', padx=8, pady=8)
        ctk.CTkLabel(left, text='Live Webcam', font=('Arial', 20, 'bold')).pack(pady=8)
        self.video = ctk.CTkLabel(left, text='Camera is OFF', fg_color='#101820', corner_radius=8)
        self.video.pack(side='top', fill='both', expand=True, padx=10, pady=5)
        controls = ctk.CTkFrame(left, fg_color='transparent')
        controls.pack(side='bottom', pady=4, before=self.video)
        ctk.CTkButton(controls, text='Start Camera', command=self.start_camera, fg_color='#15803D').pack(side='left', padx=5)
        ctk.CTkButton(controls, text='Stop Camera', command=self.stop_camera, fg_color='#B91C1C').pack(side='left', padx=5)
        ctk.CTkLabel(right, text='Detected Alphabet', font=('Arial', 22, 'bold')).pack(pady=10)
        self.prediction = ctk.CTkLabel(right, text='-', font=('Arial', 58, 'bold'), text_color='#4ADE80')
        self.prediction.pack()
        self.status = ctk.CTkLabel(right, text='Waiting for camera')
        self.status.pack(pady=4)
        self.details = ctk.CTkLabel(right, text='Hands: 0 | FPS: 0')
        self.details.pack(pady=4)
        self.progress = ctk.CTkProgressBar(right)
        self.progress.pack(fill='x', padx=25, pady=8)
        self.progress.set(0)
        self.auto_switch = ctk.CTkSwitch(right, text='Automatic letter capture', command=self.toggle_auto)
        self.auto_switch.pack(pady=6)
        self.auto_switch.select()
        self.slot_switch = ctk.CTkSwitch(right, text='Try both hand slots (experimental)')
        self.slot_switch.pack(pady=6)
        self.slot_switch.select()
        self.add_button = ctk.CTkButton(right, text='Add Letter Manually', command=self.add_letter, state='disabled')
        self.add_button.pack(pady=8)
        ctk.CTkLabel(right, text='Hold sign for 1 second.\nRemove hands briefly to repeat a letter.', wraplength=300).pack(pady=5)
        bottom = ctk.CTkFrame(self)
        bottom.pack(side='bottom', fill='x', padx=12, pady=6)
        ctk.CTkLabel(bottom, text='Recognized Text', font=('Arial', 20, 'bold')).pack(pady=5)
        self.textbox = ctk.CTkTextbox(bottom, height=100, font=('Arial', 24), wrap='word')
        self.textbox.pack(fill='x', padx=12, pady=5)
        self.textbox.configure(state='disabled')
        buttons = ctk.CTkFrame(bottom, fg_color='transparent')
        buttons.pack(pady=8)
        for label, command in [('Space', self.add_space), ('Backspace', self.backspace), ('Clear Text', self.clear_text), ('Speak Text', self.speak_text)]:
            ctk.CTkButton(buttons, text=label, command=command, width=125).pack(side='left', padx=4)
        panel.pack(fill='both', expand=True, padx=12, pady=4)
        self.bind('<Return>', lambda event: self.add_letter())
        self.bind('<space>', lambda event: self.add_space())

    def toggle_auto(self):
        self.reset_capture()
        self.progress.set(0)

    def start_camera(self):
        if self.running:
            return
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.status.configure(text='Unable to open camera')
            return
        self.running = True
        self.history.clear()
        self.reset_capture()
        self.previous_time = time.perf_counter()
        self.update_frame()

    def stop_camera(self):
        self.running = False
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.history.clear()
        self.reset_capture()
        self.current_letter = ''
        self.video.configure(image=None, text='Camera is OFF')
        self.video.image = None
        self.prediction.configure(text='-')
        self.status.configure(text='Camera stopped')
        self.details.configure(text='Hands: 0 | FPS: 0')
        self.progress.set(0)
        self.add_button.configure(state='disabled')

    def classify(self, result):
        coords = extract_84_features_corrected(result).reshape(1, 84)
        candidates = coords
        if len(result.hand_landmarks) == 1 and self.slot_switch.get():
            swapped = np.concatenate([coords[:, 42:], coords[:, :42]], axis=1)
            candidates = np.vstack([coords, swapped])
        features = compute_features(candidates)[:, indices]
        predictions = model.predict(features)
        scores = np.sort(np.asarray(model.decision_function(features)), axis=1)
        margins = scores[:, -1] - scores[:, -2]
        best = int(np.argmax(margins))
        return str(encoder.inverse_transform(predictions)[best]), float(margins[best])

    def draw_landmarks(self, frame, result):
        h, w = frame.shape[:2]
        for hand in result.hand_landmarks:
            points = [(int(lm.x*w), int(lm.y*h)) for lm in hand]
            for a, b in CONNECTIONS:
                cv2.line(frame, points[a], points[b], (0,255,0), 2)
            for p in points:
                cv2.circle(frame, p, 3, (0,0,255), -1)

    def automatic_capture(self, hand_count):
        self.progress.set(0)
        if not self.auto_switch.get():
            return
        now = time.monotonic()
        if hand_count == 0:
            if self.no_hand_since is None:
                self.no_hand_since = now
            if now - self.no_hand_since >= self.release_duration:
                self.last_added_letter = ''
            self.stable_letter = ''
            self.stable_since = None
            return
        self.no_hand_since = None
        letter = self.current_letter
        if not letter:
            self.stable_letter = ''
            self.stable_since = None
            return
        if letter == self.last_added_letter:
            self.progress.set(1)
            self.status.configure(text='Captured - change sign or release hands')
            return
        if letter != self.stable_letter or self.stable_since is None:
            self.stable_letter = letter
            self.stable_since = now
            return
        elapsed = now - self.stable_since
        self.progress.set(min(1, elapsed / self.hold_duration))
        if elapsed >= self.hold_duration:
            self.recognized_text += letter
            self.last_added_letter = letter
            self.update_text()
            self.status.configure(text=f'Captured: {letter}')

    def update_frame(self):
        self.after_id = None
        if not self.running:
            return
        try:
            ok, frame = self.cap.read()
            if not ok:
                raise RuntimeError('Camera frame unavailable')
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = max(time.monotonic_ns() // 1000000, self.last_timestamp + 1)
            self.last_timestamp = timestamp
            result = self.detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), timestamp)
            self.current_letter = ''
            margin = 0.0
            status = 'No hand detected'
            hand_count = len(result.hand_landmarks)
            if hand_count:
                self.draw_landmarks(frame, result)
                letter, margin = self.classify(result)
                if margin >= threshold:
                    self.history.append(letter)
                    best, count = Counter(self.history).most_common(1)[0]
                    if len(self.history) >= 5 and count / len(self.history) >= 0.7 and letter == best:
                        self.current_letter = best
                        status = 'Sign recognized - hold steady'
                    else:
                        status = 'Detecting...'
                else:
                    self.history.clear()
                    status = 'Uncertain sign'
            else:
                self.history.clear()
            self.prediction.configure(text=self.current_letter or '-', text_color='#4ADE80' if self.current_letter else '#FACC15')
            self.status.configure(text=status)
            self.add_button.configure(state='normal' if self.current_letter else 'disabled')
            self.automatic_capture(hand_count)
            now = time.perf_counter()
            fps = 1 / max(now - self.previous_time, 0.000001)
            self.previous_time = now
            self.details.configure(text=f'Hands: {hand_count} | FPS: {fps:.1f}\nDecision margin: {margin:.4f}')
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            w = max(100, min(480, self.video.winfo_width()-8))
            h = max(100, min(300, self.video.winfo_height()-8))
            if w == 100 or h == 100:
                w, h = 400, 260
            scale = min(w / image.width, h / image.height)
            display = ctk.CTkImage(light_image=image, dark_image=image, size=(max(1,int(image.width*scale)), max(1,int(image.height*scale))))
            self.video.configure(image=display, text='')
            self.video.image = display
            self.after_id = self.after(10, self.update_frame)
        except Exception as exc:
            self.stop_camera()
            self.status.configure(text=f'Error: {exc}')
            import traceback
            traceback.print_exc()

    def update_text(self):
        self.textbox.configure(state='normal')
        self.textbox.delete('1.0', 'end')
        self.textbox.insert('1.0', self.recognized_text)
        self.textbox.see('end')
        self.textbox.configure(state='disabled')

    def add_letter(self):
        if self.current_letter:
            self.recognized_text += self.current_letter
            self.last_added_letter = self.current_letter
            self.update_text()

    def add_space(self):
        if self.recognized_text and not self.recognized_text.endswith(' '):
            self.recognized_text += ' '
            self.update_text()

    def backspace(self):
        self.recognized_text = self.recognized_text[:-1]
        self.update_text()

    def clear_text(self):
        self.recognized_text = ''
        self.last_added_letter = self.current_letter
        self.stable_since = None
        self.update_text()

    def speak_text(self):
        text = self.recognized_text.strip()
        if not text or self.speaking:
            return
        self.speaking = True
        def speak():
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as exc:
                print('Speech error:', exc)
            finally:
                self.speaking = False
        threading.Thread(target=speak, daemon=True).start()

    def close_app(self):
        self.stop_camera()
        self.detector.close()
        self.destroy()

if __name__ == '__main__':
    app = ISLApp()
    app.mainloop()
