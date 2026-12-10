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
        self.geometry(f'{min(1140, self.winfo_screenwidth()-60)}x{min(740, self.winfo_screenheight()-80)}')
        self.minsize(720, 480)
        self.configure(fg_color='#070D19')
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
        self.pending_letter = ''
        self.reset_capture()
        self.build_ui()
        self.protocol('WM_DELETE_WINDOW', self.close_app)

    def reset_capture(self):
        self.stable_letter = ''
        self.stable_since = None
        self.last_added_letter = ''
        self.no_hand_since = None

    def reset_confirmation(self):
        self.pending_letter = ''
        if hasattr(self, 'pending_label'):
            self.pending_label.configure(text='-')
        if hasattr(self, 'accept_button'):
            self.accept_button.configure(state='disabled')
        if hasattr(self, 'reject_button'):
            self.reject_button.configure(state='disabled')
        if hasattr(self, 'confirm_status'):
            if hasattr(self, 'confirm_switch') and self.confirm_switch.get():
                self.confirm_status.configure(text='Ready — hold sign 1s', text_color='#94A3B8')
            else:
                self.confirm_status.configure(text='Confirmation: Off', text_color='#64748B')

    def build_ui(self):
        # Dark Navy + Blue + Cyan theme palette
        navy_header = '#0B1324'
        card_bg = '#0F172A'
        inset_bg = '#081020'
        subcard_bg = '#111C33'
        border_subtle = '#1E3A5F'
        border_soft = '#172A46'
        text_primary = '#F8FAFC'
        text_secondary = '#94A3B8'
        text_muted = '#64748B'
        accent_blue = '#2563EB'
        accent_blue_hover = '#1D4ED8'
        accent_cyan = '#06B6D4'
        accent_cyan_bright = '#22D3EE'

        # Top Branding & Status Header
        header = ctk.CTkFrame(
            self,
            fg_color=navy_header,
            corner_radius=12,
            border_width=1,
            border_color=border_subtle,
        )
        header.pack(side='top', fill='x', padx=14, pady=(10, 4))

        brand_box = ctk.CTkFrame(header, fg_color='transparent')
        brand_box.pack(side='left', padx=16, pady=8)

        title_row = ctk.CTkFrame(brand_box, fg_color='transparent')
        title_row.pack(anchor='w')
        ctk.CTkLabel(
            title_row,
            text='SignBridge',
            font=('Segoe UI', 26, 'bold'),
            text_color=text_primary,
        ).pack(side='left')
        ctk.CTkLabel(
            title_row,
            text='ISL A–Z',
            font=('Segoe UI', 11, 'bold'),
            text_color=accent_cyan_bright,
            fg_color='#0E3A5C',
            corner_radius=6,
            padx=8,
            pady=2,
        ).pack(side='left', padx=(10, 0))
        ctk.CTkLabel(
            brand_box,
            text='Real-Time Indian Sign Language Recognition',
            font=('Segoe UI', 12),
            text_color=text_secondary,
        ).pack(anchor='w', pady=(1, 0))

        self.camera_badge = ctk.CTkLabel(
            header,
            text='● Camera Inactive',
            font=('Segoe UI', 12, 'bold'),
            text_color=text_secondary,
            fg_color='#13203B',
            corner_radius=999,
            padx=14,
            pady=6,
        )
        self.camera_badge.pack(side='right', padx=16)

        # Bottom Recognized Text Card (packed before expanding main panel)
        bottom = ctk.CTkFrame(
            self,
            fg_color=card_bg,
            corner_radius=14,
            border_width=1,
            border_color=border_subtle,
        )
        bottom.pack(side='bottom', fill='x', padx=14, pady=(4, 12))

        bottom_header = ctk.CTkFrame(bottom, fg_color='transparent')
        bottom_header.pack(fill='x', padx=16, pady=(10, 4))
        ctk.CTkLabel(
            bottom_header,
            text='Recognized Text',
            font=('Segoe UI', 16, 'bold'),
            text_color=text_primary,
        ).pack(side='left')
        ctk.CTkLabel(
            bottom_header,
            text='Enter: Add Letter  •  Space: Add Space',
            font=('Segoe UI', 11),
            text_color=text_muted,
        ).pack(side='right')

        self.textbox = ctk.CTkTextbox(
            bottom,
            height=76,
            font=('Segoe UI', 22),
            wrap='word',
            fg_color=inset_bg,
            border_width=1,
            border_color=border_subtle,
            corner_radius=10,
            text_color=text_primary,
            scrollbar_button_color=border_subtle,
            scrollbar_button_hover_color=accent_blue,
        )
        self.textbox.pack(fill='x', padx=16, pady=(2, 8))
        self.textbox.configure(state='disabled')

        buttons = ctk.CTkFrame(bottom, fg_color='transparent')
        buttons.pack(pady=(0, 10))
        button_styles = {
            'Space': ('#1E293B', '#334155', '#E2E8F0', '#334155'),
            'Backspace': ('#1E293B', '#334155', '#E2E8F0', '#334155'),
            'Clear Text': ('#2A1215', '#7F1D1D', '#FCA5A5', '#7F1D1D'),
            'Speak Text': ('#0284C7', '#0369A1', '#F8FAFC', '#0EA5E9'),
        }
        for label, command in [
            ('Space', self.add_space),
            ('Backspace', self.backspace),
            ('Clear Text', self.clear_text),
            ('Speak Text', self.speak_text),
        ]:
            fg, hov, txt, brd = button_styles[label]
            ctk.CTkButton(
                buttons,
                text=label,
                command=command,
                width=130,
                height=34,
                corner_radius=8,
                font=('Segoe UI', 13, 'bold'),
                fg_color=fg,
                hover_color=hov,
                text_color=txt,
                border_width=1,
                border_color=brd,
            ).pack(side='left', padx=6)

        # Main Split Workspace
        panel = ctk.CTkFrame(self, fg_color='transparent')
        panel.grid_columnconfigure(0, weight=3)
        panel.grid_columnconfigure(1, weight=2)
        panel.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(
            panel,
            fg_color=card_bg,
            corner_radius=14,
            border_width=1,
            border_color=border_subtle,
        )
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 7), pady=4)

        right = ctk.CTkFrame(
            panel,
            fg_color=card_bg,
            corner_radius=14,
            border_width=1,
            border_color=border_subtle,
        )
        right.grid(row=0, column=1, sticky='nsew', padx=(7, 0), pady=4)

        # Left Panel: Webcam Preview
        left_header = ctk.CTkFrame(left, fg_color='transparent')
        left_header.pack(fill='x', padx=16, pady=(10, 4))
        ctk.CTkLabel(
            left_header,
            text='Live Webcam',
            font=('Segoe UI', 17, 'bold'),
            text_color=text_primary,
        ).pack(side='left')
        ctk.CTkLabel(
            left_header,
            text='MediaPipe Landmarks',
            font=('Segoe UI', 11),
            text_color='#38BDF8',
        ).pack(side='right')

        controls = ctk.CTkFrame(left, fg_color='transparent')
        controls.pack(side='bottom', pady=(4, 12))
        ctk.CTkButton(
            controls,
            text='Start Camera',
            command=self.start_camera,
            fg_color='#059669',
            hover_color='#047857',
            text_color='#FFFFFF',
            width=145,
            height=36,
            corner_radius=9,
            font=('Segoe UI', 13, 'bold'),
        ).pack(side='left', padx=6)
        ctk.CTkButton(
            controls,
            text='Stop Camera',
            command=self.stop_camera,
            fg_color='#B91C1C',
            hover_color='#991B1B',
            text_color='#FFFFFF',
            width=145,
            height=36,
            corner_radius=9,
            font=('Segoe UI', 13, 'bold'),
        ).pack(side='left', padx=6)

        video_frame = ctk.CTkFrame(
            left,
            fg_color='#060C18',
            corner_radius=12,
            border_width=1,
            border_color=border_soft,
        )
        video_frame.pack(side='top', fill='both', expand=True, padx=14, pady=(4, 8))
        self.video = ctk.CTkLabel(
            video_frame,
            text='Camera is OFF',
            font=('Segoe UI', 16, 'bold'),
            text_color=text_muted,
            fg_color='#060C18',
            corner_radius=10,
        )
        self.video.pack(fill='both', expand=True, padx=4, pady=4)

        # Right Panel: Detected Alphabet & Controls
        ctk.CTkLabel(
            right,
            text='Detected Alphabet',
            font=('Segoe UI', 17, 'bold'),
            text_color=text_primary,
        ).pack(pady=(8, 4))

        pred_card = ctk.CTkFrame(
            right,
            fg_color=inset_bg,
            corner_radius=12,
            border_width=1,
            border_color=border_subtle,
        )
        pred_card.pack(fill='x', padx=16, pady=(0, 6))
        self.prediction = ctk.CTkLabel(
            pred_card,
            text='-',
            font=('Segoe UI', 52, 'bold'),
            text_color='#4ADE80',
        )
        self.prediction.pack(pady=(4, 0))
        self.status = ctk.CTkLabel(
            pred_card,
            text='Waiting for camera',
            font=('Segoe UI', 12, 'bold'),
            text_color=text_secondary,
        )
        self.status.pack(pady=(0, 6))

        confirm_card = ctk.CTkFrame(
            right,
            fg_color=subcard_bg,
            corner_radius=10,
            border_width=1,
            border_color=border_subtle,
        )
        confirm_card.pack(fill='x', padx=16, pady=(0, 6))
        confirm_top = ctk.CTkFrame(confirm_card, fg_color='transparent')
        confirm_top.pack(fill='x', padx=12, pady=(6, 4))
        ctk.CTkLabel(
            confirm_top,
            text='Pending:',
            font=('Segoe UI', 12, 'bold'),
            text_color=text_secondary,
        ).pack(side='left')
        self.pending_label = ctk.CTkLabel(
            confirm_top,
            text='-',
            font=('Segoe UI', 20, 'bold'),
            text_color=accent_cyan_bright,
        )
        self.pending_label.pack(side='left', padx=(6, 0))
        self.confirm_status = ctk.CTkLabel(
            confirm_top,
            text='Confirmation: Off',
            font=('Segoe UI', 11, 'bold'),
            text_color=text_muted,
        )
        self.confirm_status.pack(side='right')

        confirm_btns = ctk.CTkFrame(confirm_card, fg_color='transparent')
        confirm_btns.pack(fill='x', padx=12, pady=(0, 8))
        confirm_btns.grid_columnconfigure(0, weight=1)
        confirm_btns.grid_columnconfigure(1, weight=1)
        self.accept_button = ctk.CTkButton(
            confirm_btns,
            text='Accept Letter',
            command=self.accept_letter,
            state='disabled',
            height=30,
            corner_radius=8,
            font=('Segoe UI', 12, 'bold'),
            fg_color='#059669',
            hover_color='#047857',
            text_color='#FFFFFF',
            text_color_disabled=text_muted,
        )
        self.accept_button.grid(row=0, column=0, sticky='ew', padx=(0, 4))
        self.reject_button = ctk.CTkButton(
            confirm_btns,
            text='Reject Letter',
            command=self.reject_letter,
            state='disabled',
            height=30,
            corner_radius=8,
            font=('Segoe UI', 12, 'bold'),
            fg_color='#B91C1C',
            hover_color='#991B1B',
            text_color='#FFFFFF',
            text_color_disabled=text_muted,
        )
        self.reject_button.grid(row=0, column=1, sticky='ew', padx=(4, 0))

        self.progress = ctk.CTkProgressBar(
            right,
            height=10,
            corner_radius=6,
            fg_color='#1E293B',
            progress_color=accent_cyan,
            border_width=0,
        )
        self.progress.pack(fill='x', padx=20, pady=(0, 6))
        self.progress.set(0)

        metrics_card = ctk.CTkFrame(
            right,
            fg_color=navy_header,
            corner_radius=10,
            border_width=1,
            border_color=border_soft,
        )
        metrics_card.pack(fill='x', padx=16, pady=(0, 6))
        self.details = ctk.CTkLabel(
            metrics_card,
            text='Hands: 0 | FPS: 0',
            font=('Consolas', 11),
            text_color=text_secondary,
            justify='center',
        )
        self.details.pack(pady=4)

        controls_card = ctk.CTkFrame(
            right,
            fg_color=subcard_bg,
            corner_radius=10,
            border_width=1,
            border_color=border_soft,
        )
        controls_card.pack(fill='x', padx=16, pady=(0, 6))
        self.auto_switch = ctk.CTkSwitch(
            controls_card,
            text='Automatic letter capture',
            command=self.toggle_auto,
            font=('Segoe UI', 13),
            text_color='#E2E8F0',
            fg_color='#1E293B',
            progress_color=accent_cyan,
            button_color=text_primary,
            button_hover_color=accent_cyan_bright,
        )
        self.auto_switch.pack(anchor='w', padx=14, pady=(6, 3))
        self.auto_switch.select()
        self.slot_switch = ctk.CTkSwitch(
            controls_card,
            text='Try both hand slots (experimental)',
            font=('Segoe UI', 13),
            text_color='#E2E8F0',
            fg_color='#1E293B',
            progress_color=accent_blue,
            button_color=text_primary,
            button_hover_color='#60A5FA',
        )
        self.slot_switch.pack(anchor='w', padx=14, pady=(3, 3))
        self.slot_switch.select()
        self.confirm_switch = ctk.CTkSwitch(
            controls_card,
            text='Letter Confirmation Mode',
            command=self.toggle_confirm,
            font=('Segoe UI', 13),
            text_color='#E2E8F0',
            fg_color='#1E293B',
            progress_color=accent_cyan,
            button_color=text_primary,
            button_hover_color=accent_cyan_bright,
        )
        self.confirm_switch.pack(anchor='w', padx=14, pady=(3, 6))

        self.add_button = ctk.CTkButton(
            right,
            text='Add Letter Manually',
            command=self.add_letter,
            state='disabled',
            height=34,
            corner_radius=9,
            font=('Segoe UI', 13, 'bold'),
            fg_color=accent_blue,
            hover_color=accent_blue_hover,
            text_color=text_primary,
            text_color_disabled=text_muted,
        )
        self.add_button.pack(fill='x', padx=16, pady=(0, 4))

        ctk.CTkLabel(
            right,
            text='Hold sign for 1 second.\nRemove hands briefly to repeat a letter.',
            font=('Segoe UI', 11),
            text_color=text_muted,
            wraplength=300,
            justify='center',
        ).pack(pady=(0, 6))

        panel.pack(fill='both', expand=True, padx=14, pady=2)
        self.bind('<Return>', lambda event: self.add_letter())
        self.bind('<space>', lambda event: self.add_space())

    def toggle_auto(self):
        self.reset_capture()
        self.progress.set(0)

    def toggle_confirm(self):
        self.reset_capture()
        self.reset_confirmation()
        self.progress.set(0)

    def accept_letter(self):
        letter = self.pending_letter
        if not letter:
            return
        self.pending_letter = ''
        self.accept_button.configure(state='disabled')
        self.reject_button.configure(state='disabled')
        self.recognized_text += letter
        self.last_added_letter = letter
        self.update_text()
        self.stable_letter = ''
        self.stable_since = None
        self.pending_label.configure(text='-')
        self.confirm_status.configure(text=f'Accepted: {letter}', text_color='#4ADE80')

    def reject_letter(self):
        letter = self.pending_letter
        if not letter:
            return
        self.pending_letter = ''
        self.accept_button.configure(state='disabled')
        self.reject_button.configure(state='disabled')
        self.last_added_letter = letter
        self.stable_letter = ''
        self.stable_since = None
        self.pending_label.configure(text='-')
        self.confirm_status.configure(text=f'Rejected: {letter}', text_color='#F87171')

    def start_camera(self):
        if self.running:
            return
        self.camera_badge.configure(
            text='● Initializing Camera',
            text_color='#38BDF8',
            fg_color='#0C2D48',
        )
        self.update_idletasks()
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            self.status.configure(text='Unable to open camera')
            self.camera_badge.configure(
                text='● Camera Inactive',
                text_color='#94A3B8',
                fg_color='#13203B',
            )
            return
        self.running = True
        self.camera_badge.configure(
            text='● Camera Active',
            text_color='#22D3EE',
            fg_color='#083344',
        )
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
        self.reset_confirmation()
        self.current_letter = ''
        self.video.configure(image='', text='Camera is OFF')
        self.video.image = None
        self.prediction.configure(text='-')
        self.status.configure(text='Camera stopped')
        self.camera_badge.configure(
            text='● Camera Inactive',
            text_color='#94A3B8',
            fg_color='#13203B',
        )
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
        confirm_mode = bool(self.confirm_switch.get())
        if not self.auto_switch.get() and not confirm_mode:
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
        if confirm_mode and self.pending_letter:
            self.progress.set(1)
            return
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
            if confirm_mode:
                self.pending_letter = letter
                self.last_added_letter = letter
                self.pending_label.configure(text=letter)
                self.confirm_status.configure(text=f'Pending: {letter}', text_color='#FACC15')
                self.accept_button.configure(state='normal')
                self.reject_button.configure(state='normal')
            else:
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
