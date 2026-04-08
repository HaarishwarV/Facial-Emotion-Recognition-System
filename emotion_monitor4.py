import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings("ignore")

from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
import numpy as np
from deepface import DeepFace
import time
import threading

cascade_path = 'haarcascade_frontalface_default.xml'

class DraggableWindow:
    def __init__(self):
        self.root = tk.Toplevel()
        self.root.title("🎥 Emotion Monitor")
        self.root.geometry("340x280")
        self.root.configure(bg='black')
        self.root.attributes('-topmost', True)
        self.root.overrideredirect(True)

        self.drag_start_x = 0
        self.drag_start_y = 0
        self.label = None
        self.setup_draggable()

    def setup_draggable(self):
        title_bar = tk.Frame(self.root, bg="#2c3e50", height=25)
        title_bar.pack(fill="x")

        tk.Label(
            title_bar,
            text="🎥 Emotion Monitor - Drag Me",
            bg="#2c3e50",
            fg="white",
            font=("Arial", 10, "bold"),
        ).pack(side="left", padx=10, pady=3)

        tk.Button(
            title_bar,
            text="✕",
            command=self.root.destroy,
            bg="#e74c3c",
            fg="white",
            font=("Arial", 9, "bold"),
            width=3,
        ).pack(side="right", padx=5)

        title_bar.bind("<Button-1>", self.start_drag)
        title_bar.bind("<B1-Motion>", self.drag_window)

        self.image_frame = tk.Frame(self.root, bg="black")
        self.image_frame.pack(fill="both", expand=True, padx=5, pady=5)

        self.label = tk.Label(self.image_frame, text="Video starting...", bg="black", fg="white")
        self.label.pack(expand=True)

    def start_drag(self, event):
        self.drag_start_x = event.x_root
        self.drag_start_y = event.y_root

    def drag_window(self, event):
        x = self.root.winfo_x() + event.x_root - self.drag_start_x
        y = self.root.winfo_y() + event.y_root - self.drag_start_y
        self.root.geometry(f"+{x}+{y}")

    def update_frame(self, frame, faces_detected, emotion="", progress=""):
        try:
            small_frame = cv2.resize(frame, (320, 240))
            small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            status = f"Faces: {faces_detected}"
            if emotion:
                status += f" | {emotion}"
            if progress:
                status += f" | {progress}"
            
            cv2.putText(
                small_frame,
                status,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

            img = Image.fromarray(small_frame)
            photo = ImageTk.PhotoImage(img)

            self.label.configure(image=photo)
            self.label.image = photo

        except:
            pass

class EmotionMonitorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Emotion Recognition - Camera & Video")
        self.root.geometry("700x650")

        self.running = False
        self.video_running = False
        self.camera_window = None
        self.video_window = None
        self.emotion_totals = np.zeros(7)
        self.frame_count = 0
        self.video_path = None
        self.video_cap = None

        self.setup_ui()

    def setup_ui(self):
        tk.Label(
            self.root,
            text="🎯 Emotion Recognition System",
            font=("Arial", 16, "bold"),
        ).pack(pady=10)

        main_frame = tk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        left_frame = tk.LabelFrame(main_frame, text="📹 Live Camera", bg="lightblue", font=("Arial", 12, "bold"))
        left_frame.pack(side="left", fill="both", expand=True, padx=(0,10))
        self.setup_camera_ui(left_frame)

        right_frame = tk.LabelFrame(main_frame, text="🎬 Video Analysis", bg="lightgreen", font=("Arial", 12, "bold"))
        right_frame.pack(side="right", fill="both", expand=True, padx=(10,0))
        self.setup_video_ui(right_frame)

        results_frame = tk.LabelFrame(self.root, text="📊 Emotion Results", font=("Arial", 12, "bold"))
        results_frame.pack(pady=10, padx=20, fill="both", expand=True)

        self.results_text = tk.Text(results_frame, height=8, font=("Consolas", 10))
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)
        self.results_text.pack(side="left", fill="both", expand=True, padx=5, pady=5)
        scrollbar.pack(side="right", fill="y")

        tk.Button(
            self.root,
            text="💾 SAVE RESULTS",
            command=self.save_results,
            bg="#2196F3",
            fg="white",
            font=("Arial", 10, "bold"),
        ).pack(pady=10)

    def setup_camera_ui(self, parent):
        time_frame = tk.LabelFrame(parent, text="Duration")
        time_frame.pack(pady=5, padx=10, fill="x")

        duration_frame = tk.Frame(time_frame)
        duration_frame.pack(pady=5)

        tk.Label(duration_frame, text="Seconds:").grid(row=0, column=0, sticky="w")
        self.sec_var = tk.StringVar(value="30")
        tk.Entry(duration_frame, textvariable=self.sec_var, width=8).grid(row=0, column=1, padx=5)

        tk.Label(duration_frame, text="Minutes:").grid(row=0, column=2, sticky="w", padx=(15, 0))
        self.min_var = tk.StringVar(value="0")
        tk.Entry(duration_frame, textvariable=self.min_var, width=8).grid(row=0, column=3, padx=5)

        btn_frame = tk.Frame(parent)
        btn_frame.pack(pady=10)

        self.start_btn = tk.Button(
            btn_frame, text="🚀 START CAMERA", command=self.start_monitoring,
            bg="#4CAF50", fg="white", font=("Arial", 10, "bold"), width=14, height=2,
        )
        self.start_btn.pack(side="left", padx=5)

        self.stop_btn = tk.Button(
            btn_frame, text="⏹ STOP CAMERA", command=self.stop_monitoring,
            bg="#f44336", fg="white", font=("Arial", 10, "bold"), width=14, height=2, state="disabled",
        )
        self.stop_btn.pack(side="left", padx=5)

        self.camera_toggle = tk.BooleanVar(value=True)
        tk.Checkbutton(parent, text="📹 Show Camera Window", variable=self.camera_toggle).pack(pady=5)

        self.camera_status_var = tk.StringVar(value="✅ Camera ready")
        tk.Label(parent, textvariable=self.camera_status_var, font=("Arial", 10), fg="green").pack(pady=5)

    def setup_video_ui(self, parent):
        video_frame = tk.Frame(parent)
        video_frame.pack(pady=5, padx=10, fill="x")
        
        tk.Button(
            video_frame, text="📂 SELECT VIDEO", command=self.select_video,
            bg="#FF9800", fg="white", font=("Arial", 10, "bold"), width=20,
        ).pack(pady=5)

        self.video_label = tk.Label(video_frame, text="No video selected", fg="gray")
        self.video_label.pack(pady=5)

        self.video_toggle = tk.BooleanVar(value=True)
        tk.Checkbutton(parent, text="🎥 Show Video Window", variable=self.video_toggle).pack(pady=5)

        vbtn_frame = tk.Frame(parent)
        vbtn_frame.pack(pady=10)

        self.video_start_btn = tk.Button(
            vbtn_frame, text="▶️ ANALYZE VIDEO", command=self.start_video_analysis,
            bg="#03F613", fg="white", font=("Arial", 10, "bold"), width=14, height=2, state="disabled",
        )
        self.video_start_btn.pack(side="left", padx=5)

        self.video_stop_btn = tk.Button(
            vbtn_frame, text="⏹ STOP VIDEO", command=self.stop_video_analysis,
            bg="#f44336", fg="white", font=("Arial", 10, "bold"), width=14, height=2, state="disabled",
        )
        self.video_stop_btn.pack(side="left", padx=5)

        self.video_status_var = tk.StringVar(value="👆 Select a video first")
        tk.Label(parent, textvariable=self.video_status_var, font=("Arial", 10), fg="orange").pack(pady=5)

    def select_video(self):
        filetypes = [
            ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
            ("MP4 files", "*.mp4"),
            ("All files", "*.*")
        ]
        self.video_path = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
        if self.video_path:
            self.video_label.config(text=os.path.basename(self.video_path), fg="green")
            self.video_start_btn.config(state="normal")
            self.video_status_var.set("✅ Video selected - Click ANALYZE")

    def get_duration_seconds(self):
        try:
            s = int(self.sec_var.get() or 0)
            m = int(self.min_var.get() or 0)
            total = m * 60 + s
            return max(total, 1)
        except ValueError:
            return 30

    def test_camera(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        ret, frame = cap.read()
        cap.release()
        return ret

    def start_monitoring(self):
        if not self.test_camera():
            messagebox.showerror("Camera Error", "Cannot access camera!")
            return

        duration = self.get_duration_seconds()
        self.camera_status_var.set(f"🎥 Monitoring for {duration}s...")
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.running = True
        self.emotion_totals = np.zeros(7)
        self.frame_count = 0

        if self.camera_toggle.get():
            self.camera_window = DraggableWindow()

        thread = threading.Thread(target=self.run_monitoring, args=(duration,))
        thread.daemon = True
        thread.start()

    def stop_monitoring(self):
        self.running = False
        self.camera_status_var.set("Stopping camera...")

    def run_monitoring(self, duration_seconds):
        try:
            cap = cv2.VideoCapture(0)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            for _ in range(20):
                cap.read()
                time.sleep(0.05)

            face_cascade = cv2.CascadeClassifier(cascade_path)
            emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
            start_time = time.time()

            while self.running and (time.time() - start_time) < duration_seconds:
                ret, frame = cap.read()
                if not ret:
                    continue

                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

                dominant_emotion = "none"
                faces_detected = len(faces)

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

                    if w * h > 5000:
                        face_roi = frame[y:y + h, x:x + w]
                        try:
                            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                            emotions = result[0]['emotion']
                            dominant = max(emotions.items(), key=lambda x: x[1])

                            neutral_score = emotions.get('neutral', 0)
                            happy_score = emotions['happy']
                            if happy_score < neutral_score * 1.2:
                                dominant_emotion = 'neutral'
                            else:
                                dominant_emotion = dominant[0]

                            cv2.putText(frame, dominant_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                            for i, label in enumerate(emotion_labels):
                                self.emotion_totals[i] += emotions.get(label, 0)
                            self.frame_count += 1

                        except:
                            cv2.putText(frame, "analyzing", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if self.camera_toggle.get() and self.camera_window:
                    self.camera_window.update_frame(frame, faces_detected, dominant_emotion)

                time.sleep(0.05)  # Live camera timing

            cap.release()
            if self.camera_window:
                self.camera_window.root.destroy()

            self.root.after(0, self.show_results)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
        finally:
            self.root.after(0, self.reset_camera_ui)

    def start_video_analysis(self):
        if not self.video_path or not os.path.exists(self.video_path):
            messagebox.showerror("Video Error", "Please select a valid video file!")
            return

        self.video_status_var.set("🎬 Analyzing video (live speed)...")
        self.video_start_btn.config(state="disabled")
        self.video_stop_btn.config(state="normal")
        self.video_running = True
        self.emotion_totals = np.zeros(7)
        self.frame_count = 0

        if self.video_toggle.get():
            self.video_window = DraggableWindow()

        thread = threading.Thread(target=self.run_video_analysis)
        thread.daemon = True
        thread.start()

    def stop_video_analysis(self):
        self.video_running = False
        self.video_status_var.set("Stopping video...")

    def run_video_analysis(self):
        try:
            self.video_cap = cv2.VideoCapture(self.video_path)
            fps = self.video_cap.get(cv2.CAP_PROP_FPS)
            
            # Show video info
            duration = self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if fps > 0 else 0
            self.root.after(0, lambda: self.video_status_var.set(f"🎬 {duration:.1f}s video @ {fps:.1f}fps"))

            face_cascade = cv2.CascadeClassifier(cascade_path)
            emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
            
            frame_time = 1.0 / fps if fps > 0 else 0.05  # Exact video FPS timing
            start_time = time.time()

            while self.video_running and self.video_cap.isOpened():
                ret, frame = self.video_cap.read()
                if not ret:
                    break

                # 🎯 EXACT SAME PROCESSING AS LIVE CAMERA
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(40, 40))

                dominant_emotion = "none"
                faces_detected = len(faces)
                progress = f"{int(self.video_cap.get(cv2.CAP_PROP_POS_FRAMES))}/{int(self.video_cap.get(cv2.CAP_PROP_FRAME_COUNT))}"

                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 3)

                    if w * h > 5000:
                        face_roi = frame[y:y + h, x:x + w]
                        try:
                            result = DeepFace.analyze(face_roi, actions=['emotion'], enforce_detection=False)
                            emotions = result[0]['emotion']
                            dominant = max(emotions.items(), key=lambda x: x[1])

                            neutral_score = emotions.get('neutral', 0)
                            happy_score = emotions['happy']
                            if happy_score < neutral_score * 1.2:
                                dominant_emotion = 'neutral'
                            else:
                                dominant_emotion = dominant[0]

                            cv2.putText(frame, dominant_emotion, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

                            for i, label in enumerate(emotion_labels):
                                self.emotion_totals[i] += emotions.get(label, 0)
                            self.frame_count += 1

                        except:
                            cv2.putText(frame, "analyzing", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if self.video_toggle.get() and self.video_window:
                    self.video_window.update_frame(frame, faces_detected, dominant_emotion, progress)

                # 🎯 LIVE-LIKE TIMING: sleep exactly like camera (0.05s or video FPS)
                time.sleep(min(frame_time, 0.05))

            self.video_cap.release()
            if self.video_window:
                self.video_window.root.destroy()

            self.root.after(0, self.show_results)

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Video Error", str(e)))
        finally:
            self.root.after(0, self.reset_video_ui)

    def show_results(self):
        if self.frame_count == 0:
            self.results_text.insert(1.0, "❌ No faces detected")
            return

        emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        
        # ✅ FIXED: Average percentages and normalize to exactly 100%
        avg_percentages = self.emotion_totals / self.frame_count
        total = avg_percentages.sum()
        
        # Normalize to exactly 100%
        if total > 0:
            normalized_percentages = (avg_percentages / total * 100).round(1)
        else:
            normalized_percentages = np.zeros(7)

        source = "📹 Live Camera" if hasattr(self, 'running') and self.running else "🎬 Video Analysis"
        text = f"{source} RESULTS:\n\n"
        
        for label, pct in zip(emotion_labels, normalized_percentages):
            text += f"{label.capitalize():10}: {pct:5.1f}%\n"
        
        text += f"\n📊 Analyzed {self.frame_count} frames"
        text += f"\n✅ Total: {normalized_percentages.sum():.1f}% ✅"

        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)

    def save_results(self):
        if self.frame_count == 0:
            messagebox.showwarning("No data", "Run analysis first!")
            return

        emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
        avg_percentages = self.emotion_totals / self.frame_count
        total = avg_percentages.sum()
        normalized_percentages = (avg_percentages / total * 100).round(1) if total > 0 else np.zeros(7)
        
        source = "live_camera" if hasattr(self, 'running') and self.running else "video_analysis"
        
        # ✅ FIXED: Use initialfile instead of initialname for Python 3.11
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
            initialfile=f"emotion_results_{source}_{int(time.time())}",
            title="Save Emotion Results"
        )
        
        if filename:  # User clicked Save (not Cancel)
            with open(filename, 'w') as f:
                f.write("Emotion Recognition Results\n")
                f.write("=" * 40 + "\n\n")
                f.write(f"Source: {source.replace('_', ' ').title()}\n")
                f.write(f"Frames analyzed: {self.frame_count}\n\n")
                for label, pct in zip(emotion_labels, normalized_percentages):
                    f.write(f"{label.capitalize()}: {pct:.1f}%\n")
                f.write(f"\nTotal: {normalized_percentages.sum():.1f}%\n")

            messagebox.showinfo("Saved", f"Saved to:\n{filename}")
        else:
            messagebox.showinfo("Cancelled", "Save cancelled.")

    def reset_camera_ui(self):
        self.running = False
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.camera_status_var.set("✅ Camera ready")

    def reset_video_ui(self):
        self.video_running = False
        self.video_start_btn.config(state="normal" if self.video_path else "disabled")
        self.video_stop_btn.config(state="disabled")
        self.video_status_var.set("✅ Ready for next video")

if __name__ == "__main__":
    if not os.path.exists(cascade_path):
        messagebox.showerror("Missing File", f"Download {cascade_path} to folder!")
    else:
        root = tk.Tk()
        app = EmotionMonitorGUI(root)
        root.mainloop()
