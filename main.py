import os
import sys
import time
import threading
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config_manager import ConfigManager
from src.face_detector import FaceDetector
from src.analyzers import FatigueAnalyzer, GazeAnalyzer
from src.window_monitor import WindowMonitor
from src.interventions import InterventionManager
from src.data_logger import FocusDataLogger, HeatmapGenerator

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False
    print("Warning: tkinter or PIL not installed. GUI will be disabled.")


class FocusCompanionApp:
    def __init__(self):
        self.config = ConfigManager()
        
        self.camera_index = self.config.getint('camera_index', 0)
        self.camera_width = self.config.getint('camera_width', 640)
        self.camera_height = self.config.getint('camera_height', 480)
        
        self.face_detector = None
        self.fatigue_analyzer = None
        self.gaze_analyzer = None
        self.window_monitor = None
        self.intervention_manager = None
        self.data_logger = None
        self.heatmap_generator = None
        
        self.cap = None
        self.is_running = False
        self.monitor_thread = None
        
        self.fatigue_intervention_threshold = 0.6
        self.distraction_intervention_threshold = 0.6
        
        self.current_fatigue_status = {}
        self.current_distraction_status = {}
        self.current_window_status = {}
        self.current_gaze_direction = "center"
        
        self.root = None
        self.video_label = None
        self.status_labels = {}
        self.color_indicator = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        try:
            shape_predictor_path = self.config.get('shape_predictor_path')
            if not os.path.isabs(shape_predictor_path):
                shape_predictor_path = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    shape_predictor_path
                )
            
            self.face_detector = FaceDetector(shape_predictor_path)
        except Exception as e:
            print(f"Warning: Failed to initialize face detector: {e}")
            print("Please ensure dlib shape predictor model is downloaded.")
            self.face_detector = None
        
        self.fatigue_analyzer = FatigueAnalyzer(
            eye_ar_thresh=self.config.getfloat('eye_ar_thresh', 0.3),
            eye_ar_consec_frames=self.config.getint('eye_ar_consec_frames', 3),
            mouth_ar_thresh=self.config.getfloat('mouth_ar_thresh', 0.5),
            yawn_duration_threshold=self.config.getfloat('yawn_duration_threshold', 2.0)
        )
        
        self.gaze_analyzer = GazeAnalyzer(
            gaze_away_threshold=self.config.getfloat('gaze_away_threshold', 5.0),
            distraction_threshold=self.config.getfloat('distraction_threshold', 10.0)
        )
        
        self.window_monitor = WindowMonitor(
            work_apps=self.config.getlist('work_apps'),
            entertainment_apps=self.config.getlist('entertainment_apps'),
            social_apps=self.config.getlist('social_apps')
        )
        
        self.intervention_manager = InterventionManager(
            mode=self.config.get('intervention_mode', 'both'),
            default_temp=self.config.getint('light_color_temp', 6500),
            volume=self.config.getfloat('sound_volume', 0.3)
        )
        
        log_path = self.config.get('data_log_path')
        if not os.path.isabs(log_path):
            log_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                log_path
            )
        
        self.data_logger = FocusDataLogger(
            log_path=log_path,
            log_interval=self.config.getint('log_interval', 10)
        )
        
        self.heatmap_generator = HeatmapGenerator(log_path=log_path)
    
    def start_camera(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        
        if not self.cap.isOpened():
            raise RuntimeError("Failed to open camera")
    
    def stop_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None
    
    def process_frame(self):
        if not self.cap or not self.cap.isOpened():
            return None
        
        ret, frame = self.cap.read()
        if not ret:
            return None
        
        frame = cv2.flip(frame, 1)
        
        if self.face_detector:
            gray, rects = self.face_detector.detect_face(frame)
            
            if len(rects) > 0:
                rect = rects[0]
                shape = self.face_detector.get_landmarks(gray, rect)
                
                fatigue_info = self.face_detector.detect_fatigue(shape)
                gaze_direction, is_looking_away = self.face_detector.analyze_gaze(shape)
                
                self.current_fatigue_status = self.fatigue_analyzer.update(fatigue_info)
                self.current_distraction_status = self.gaze_analyzer.update(gaze_direction, is_looking_away)
                self.current_gaze_direction = gaze_direction
                
                frame = self.face_detector.draw_landmarks(frame, shape, fatigue_info, gaze_direction)
                
                self.current_window_status = self.window_monitor.get_status()
                
                self.data_logger.log_data(
                    self.current_fatigue_status,
                    self.current_distraction_status,
                    self.current_window_status,
                    self.current_gaze_direction
                )
                
                self._check_intervention()
        
        return frame
    
    def _check_intervention(self):
        fatigue_score = self.current_fatigue_status.get('fatigue_score', 0.0)
        distraction_score = self.current_distraction_status.get('distraction_score', 0.0)
        
        if fatigue_score >= self.fatigue_intervention_threshold:
            if not self.intervention_manager.intervention_active:
                self.intervention_manager.start_intervention('fatigue')
        elif distraction_score >= self.distraction_intervention_threshold:
            if not self.intervention_manager.intervention_active:
                self.intervention_manager.start_intervention('distraction')
        else:
            if self.intervention_manager.intervention_active:
                self.intervention_manager.stop_intervention()
    
    def _monitor_loop(self):
        while self.is_running:
            frame = self.process_frame()
            
            if frame is not None and self.root and self.video_label:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                imgtk = ImageTk.PhotoImage(image=img)
                
                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)
                
                self._update_status_display()
            
            time.sleep(0.033)
    
    def _update_status_display(self):
        if not self.root:
            return
        
        fatigue_level = self.current_fatigue_status.get('fatigue_level', 'normal')
        distraction_level = self.current_distraction_status.get('distraction_level', 'focused')
        app_category = self.current_window_status.get('current_app_category', 'unknown')
        
        if 'fatigue' in self.status_labels:
            self.status_labels['fatigue'].config(
                text=f"疲劳状态: {fatigue_level} ({self.current_fatigue_status.get('fatigue_score', 0.0):.2f})"
            )
        
        if 'distraction' in self.status_labels:
            self.status_labels['distraction'].config(
                text=f"注意力状态: {distraction_level} ({self.current_distraction_status.get('distraction_score', 0.0):.2f})"
            )
        
        if 'gaze' in self.status_labels:
            self.status_labels['gaze'].config(
                text=f"视线方向: {self.current_gaze_direction}"
            )
        
        if 'app' in self.status_labels:
            self.status_labels['app'].config(
                text=f"当前应用: {app_category}"
            )
        
        if self.color_indicator and self.intervention_manager:
            temp, rgb = self.intervention_manager.light_controller.current_temp, self.intervention_manager.light_controller.get_current_rgb()
            hex_color = f'#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'
            self.color_indicator.config(bg=hex_color)
    
    def start(self):
        self.start_camera()
        self.window_monitor.start()
        self.is_running = True
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop(self):
        self.is_running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        self.stop_camera()
        self.window_monitor.stop()
        self.intervention_manager.stop()
    
    def create_gui(self):
        if not TKINTER_AVAILABLE:
            print("GUI not available. Running in headless mode.")
            return
        
        self.root = tk.Tk()
        self.root.title("桌面专注力伴侣")
        self.root.geometry("800x700")
        self.root.resizable(True, True)
        
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        video_frame = ttk.LabelFrame(main_frame, text="摄像头画面", padding="5")
        video_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.video_label = ttk.Label(video_frame)
        self.video_label.pack(fill=tk.BOTH, expand=True)
        
        status_frame = ttk.LabelFrame(main_frame, text="状态信息", padding="5")
        status_frame.pack(fill=tk.X, pady=5)
        
        self.status_labels['fatigue'] = ttk.Label(status_frame, text="疲劳状态: 正常", font=("Arial", 10))
        self.status_labels['fatigue'].pack(anchor=tk.W)
        
        self.status_labels['distraction'] = ttk.Label(status_frame, text="注意力状态: 专注", font=("Arial", 10))
        self.status_labels['distraction'].pack(anchor=tk.W)
        
        self.status_labels['gaze'] = ttk.Label(status_frame, text="视线方向: 中心", font=("Arial", 10))
        self.status_labels['gaze'].pack(anchor=tk.W)
        
        self.status_labels['app'] = ttk.Label(status_frame, text="当前应用: 未知", font=("Arial", 10))
        self.status_labels['app'].pack(anchor=tk.W)
        
        color_frame = ttk.LabelFrame(main_frame, text="环境光色温模拟", padding="5")
        color_frame.pack(fill=tk.X, pady=5)
        
        self.color_indicator = tk.Label(color_frame, text="当前色温", bg='#ffffff', width=20, height=2)
        self.color_indicator.pack(pady=5)
        
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=10)
        
        self.start_btn = ttk.Button(control_frame, text="开始监控", command=self._toggle_monitoring)
        self.start_btn.pack(side=tk.LEFT, padx=5)
        
        heatmap_btn = ttk.Button(control_frame, text="生成热力图", command=self._generate_heatmap)
        heatmap_btn.pack(side=tk.LEFT, padx=5)
        
        report_btn = ttk.Button(control_frame, text="生成日报", command=self._generate_report)
        report_btn.pack(side=tk.LEFT, padx=5)
        
        settings_btn = ttk.Button(control_frame, text="设置", command=self._show_settings)
        settings_btn.pack(side=tk.RIGHT, padx=5)
        
        self.root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        self.root.mainloop()
    
    def _toggle_monitoring(self):
        if self.is_running:
            self.stop()
            self.start_btn.config(text="开始监控")
        else:
            self.start()
            self.start_btn.config(text="停止监控")
    
    def _generate_heatmap(self):
        try:
            output_path = self.heatmap_generator.generate_heatmap()
            if output_path:
                messagebox.showinfo("成功", f"热力图已生成: {output_path}")
            else:
                messagebox.showwarning("警告", "未能生成热力图，请确保有记录的数据")
        except Exception as e:
            messagebox.showerror("错误", f"生成热力图失败: {e}")
    
    def _generate_report(self):
        try:
            output_path = self.heatmap_generator.generate_daily_report()
            if output_path:
                messagebox.showinfo("成功", f"日报已生成: {output_path}")
            else:
                messagebox.showwarning("警告", "未能生成日报，请确保有记录的数据")
        except Exception as e:
            messagebox.showerror("错误", f"生成日报失败: {e}")
    
    def _show_settings(self):
        settings_window = tk.Toplevel(self.root)
        settings_window.title("设置")
        settings_window.geometry("400x500")
        settings_window.resizable(False, False)
        
        frame = ttk.Frame(settings_window, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="干预模式:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        intervention_mode = tk.StringVar(value=self.config.get('intervention_mode', 'both'))
        ttk.Radiobutton(frame, text="仅灯光", variable=intervention_mode, value='light').pack(anchor=tk.W)
        ttk.Radiobutton(frame, text="仅声音", variable=intervention_mode, value='sound').pack(anchor=tk.W)
        ttk.Radiobutton(frame, text="灯光+声音", variable=intervention_mode, value='both').pack(anchor=tk.W)
        
        ttk.Separator(frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        
        ttk.Label(frame, text="疲劳干预阈值 (0-1):", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        fatigue_frame = ttk.Frame(frame)
        fatigue_frame.pack(fill=tk.X, pady=2)
        
        fatigue_var = tk.DoubleVar(value=self.fatigue_intervention_threshold)
        fatigue_scale = ttk.Scale(fatigue_frame, from_=0.1, to=1.0, variable=fatigue_var, orient=tk.HORIZONTAL)
        fatigue_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        fatigue_label = ttk.Label(fatigue_frame, text=f"{self.fatigue_intervention_threshold:.1f}", width=5)
        fatigue_label.pack(side=tk.RIGHT)
        
        def update_fatigue_label(*args):
            fatigue_label.config(text=f"{fatigue_var.get():.1f}")
        
        fatigue_var.trace('w', update_fatigue_label)
        
        ttk.Label(frame, text="分心干预阈值 (0-1):", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        distraction_frame = ttk.Frame(frame)
        distraction_frame.pack(fill=tk.X, pady=2)
        
        distraction_var = tk.DoubleVar(value=self.distraction_intervention_threshold)
        distraction_scale = ttk.Scale(distraction_frame, from_=0.1, to=1.0, variable=distraction_var, orient=tk.HORIZONTAL)
        distraction_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        distraction_label = ttk.Label(distraction_frame, text=f"{self.distraction_intervention_threshold:.1f}", width=5)
        distraction_label.pack(side=tk.RIGHT)
        
        def update_distraction_label(*args):
            distraction_label.config(text=f"{distraction_var.get():.1f}")
        
        distraction_var.trace('w', update_distraction_label)
        
        ttk.Separator(frame, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=10)
        
        ttk.Label(frame, text="声音类型:", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        sound_var = tk.StringVar(value=self.config.get('sound_type', 'rain'))
        sound_combo = ttk.Combobox(frame, textvariable=sound_var, values=['rain', 'ocean', 'wind', 'white_noise'], state='readonly')
        sound_combo.pack(fill=tk.X, pady=2)
        
        ttk.Label(frame, text="音量 (0-1):", font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=5)
        
        volume_frame = ttk.Frame(frame)
        volume_frame.pack(fill=tk.X, pady=2)
        
        volume_var = tk.DoubleVar(value=self.config.getfloat('sound_volume', 0.3))
        volume_scale = ttk.Scale(volume_frame, from_=0.0, to=1.0, variable=volume_var, orient=tk.HORIZONTAL)
        volume_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        volume_label = ttk.Label(volume_frame, text=f"{self.config.getfloat('sound_volume', 0.3):.1f}", width=5)
        volume_label.pack(side=tk.RIGHT)
        
        def update_volume_label(*args):
            volume_label.config(text=f"{volume_var.get():.1f}")
        
        volume_var.trace('w', update_volume_label)
        
        def save_settings():
            self.config.set('intervention_mode', intervention_mode.get())
            self.config.set('sound_type', sound_var.get())
            self.config.set('sound_volume', str(volume_var.get()))
            
            self.fatigue_intervention_threshold = fatigue_var.get()
            self.distraction_intervention_threshold = distraction_var.get()
            
            self.intervention_manager.set_mode(intervention_mode.get())
            self.intervention_manager.noise_player.set_volume(volume_var.get())
            
            messagebox.showinfo("成功", "设置已保存")
            settings_window.destroy()
        
        button_frame = ttk.Frame(frame)
        button_frame.pack(fill=tk.X, pady=20)
        
        ttk.Button(button_frame, text="保存", command=save_settings).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="取消", command=settings_window.destroy).pack(side=tk.RIGHT)
    
    def _on_closing(self):
        self.stop()
        self.root.destroy()
    
    def run_headless(self):
        print("Starting Focus Companion in headless mode...")
        self.start()
        
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping...")
            self.stop()


def main():
    app = FocusCompanionApp()
    
    if len(sys.argv) > 1 and sys.argv[1] == '--headless':
        app.run_headless()
    else:
        if TKINTER_AVAILABLE:
            app.create_gui()
        else:
            print("GUI not available. Running in headless mode.")
            app.run_headless()


if __name__ == '__main__':
    main()
