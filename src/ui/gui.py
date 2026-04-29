import os
import sys
import threading
import time
from typing import Any, Dict, Optional, Callable
from datetime import datetime

from ..core import (
    get_logger,
    FocusServiceState,
    FocusServiceStatus,
    FatigueLevel,
    DistractionLevel,
    AppCategory,
    InterventionType
)

try:
    import tkinter as tk
    from tkinter import ttk, messagebox
    from PIL import Image, ImageTk
    import cv2
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False


class FocusServiceGUI:
    def __init__(self, service):
        self._service = service
        self._logger = get_logger()
        
        self._root: Optional[tk.Tk] = None
        self._video_label: Optional[ttk.Label] = None
        self._status_labels: Dict[str, ttk.Label] = {}
        self._color_indicator: Optional[tk.Label] = None
        self._control_buttons: Dict[str, ttk.Button] = {}
        
        self._current_frame = None
        self._after_id: Optional[str] = None
        self._running = False
        
        self._light_intervention = self._service.get_light_intervention()
    
    def create(self) -> bool:
        if not TKINTER_AVAILABLE:
            self._logger.error("Tkinter or PIL not available")
            return False
        
        self._root = tk.Tk()
        self._root.title("桌面专注力伴侣")
        self._root.geometry("900x750")
        self._root.resizable(True, True)
        
        self._setup_styles()
        self._create_main_frame()
        self._setup_callbacks()
        
        self._root.protocol("WM_DELETE_WINDOW", self._on_closing)
        
        return True
    
    def _setup_styles(self) -> None:
        style = ttk.Style()
        style.theme_use('clam')
        
        style.configure('Title.TLabel', font=('Microsoft YaHei UI', 14, 'bold'))
        style.configure('Status.TLabel', font=('Microsoft YaHei UI', 10))
        style.configure('Header.TLabelframe.Label', font=('Microsoft YaHei UI', 10, 'bold'))
    
    def _create_main_frame(self) -> None:
        if self._root is None:
            return
        
        main_frame = ttk.Frame(self._root, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        title_label = ttk.Label(
            main_frame, 
            text="🎯 桌面专注力伴侣",
            style='Title.TLabel'
        )
        title_label.pack(pady=(0, 10))
        
        self._create_video_panel(main_frame)
        self._create_status_panel(main_frame)
        self._create_light_indicator(main_frame)
        self._create_control_panel(main_frame)
    
    def _create_video_panel(self, parent: ttk.Frame) -> None:
        video_frame = ttk.LabelFrame(
            parent, 
            text="📷 摄像头画面",
            style='Header.TLabelframe',
            padding="10"
        )
        video_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self._video_label = ttk.Label(video_frame)
        self._video_label.pack(fill=tk.BOTH, expand=True)
        
        placeholder = tk.Frame(video_frame, bg='#2c3e50', width=640, height=480)
        placeholder.pack(fill=tk.BOTH, expand=True)
        
        placeholder_label = ttk.Label(
            placeholder,
            text="点击「开始监控」启动摄像头",
            font=('Microsoft YaHei UI', 12),
            foreground='white',
            background='#2c3e50'
        )
        placeholder_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        
        self._video_placeholder = placeholder
    
    def _create_status_panel(self, parent: ttk.Frame) -> None:
        status_frame = ttk.LabelFrame(
            parent,
            text="📊 实时状态",
            style='Header.TLabelframe',
            padding="10"
        )
        status_frame.pack(fill=tk.X, pady=5)
        
        grid_frame = ttk.Frame(status_frame)
        grid_frame.pack(fill=tk.X)
        
        status_items = [
            ('fatigue', "😴 疲劳状态", "normal"),
            ('distraction', "👀 注意力", "focused"),
            ('gaze', "🎯 视线方向", "center"),
            ('app', "💻 当前应用", "unknown"),
            ('focus_score', "⭐ 专注评分", "0.00")
        ]
        
        for i, (key, label_text, default_value) in enumerate(status_items):
            row = i // 2
            col = (i % 2) * 2
            
            label = ttk.Label(grid_frame, text=f"{label_text}:", style='Status.TLabel')
            label.grid(row=row, column=col, sticky=tk.W, padx=(0, 5), pady=3)
            
            value_label = ttk.Label(
                grid_frame, 
                text=default_value,
                style='Status.TLabel',
                foreground='#2c3e50'
            )
            value_label.grid(row=row, column=col+1, sticky=tk.W, pady=3)
            
            self._status_labels[key] = value_label
        
        grid_frame.columnconfigure(1, weight=1)
        grid_frame.columnconfigure(3, weight=1)
    
    def _create_light_indicator(self, parent: ttk.Frame) -> None:
        light_frame = ttk.LabelFrame(
            parent,
            text="💡 环境光色温模拟",
            style='Header.TLabelframe',
            padding="10"
        )
        light_frame.pack(fill=tk.X, pady=5)
        
        self._color_indicator = tk.Label(
            light_frame,
            text="当前色温: 6500K (日光白)",
            bg='#ffffff',
            font=('Microsoft YaHei UI', 10),
            width=30,
            height=2,
            relief=tk.SUNKEN
        )
        self._color_indicator.pack(pady=5)
        
        self._color_temp_label = ttk.Label(
            light_frame,
            text="色温: 6500K",
            style='Status.TLabel'
        )
        self._color_temp_label.pack()
    
    def _create_control_panel(self, parent: ttk.Frame) -> None:
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, pady=10)
        
        left_buttons = ttk.Frame(control_frame)
        left_buttons.pack(side=tk.LEFT)
        
        self._control_buttons['start'] = ttk.Button(
            left_buttons,
            text="▶ 开始监控",
            command=self._toggle_monitoring,
            width=15
        )
        self._control_buttons['start'].pack(side=tk.LEFT, padx=5)
        
        self._control_buttons['heatmap'] = ttk.Button(
            left_buttons,
            text="📊 生成热力图",
            command=self._generate_heatmap,
            width=15
        )
        self._control_buttons['heatmap'].pack(side=tk.LEFT, padx=5)
        
        self._control_buttons['report'] = ttk.Button(
            left_buttons,
            text="📈 生成日报",
            command=self._generate_report,
            width=15
        )
        self._control_buttons['report'].pack(side=tk.LEFT, padx=5)
        
        right_buttons = ttk.Frame(control_frame)
        right_buttons.pack(side=tk.RIGHT)
        
        self._control_buttons['settings'] = ttk.Button(
            right_buttons,
            text="⚙ 设置",
            command=self._show_settings,
            width=10
        )
        self._control_buttons['settings'].pack(side=tk.RIGHT, padx=5)
        
        self._control_buttons['help'] = ttk.Button(
            right_buttons,
            text="❓ 帮助",
            command=self._show_help,
            width=10
        )
        self._control_buttons['help'].pack(side=tk.RIGHT, padx=5)
    
    def _setup_callbacks(self) -> None:
        self._service.add_status_callback(self._on_status_update)
        self._service.add_frame_callback(self._on_frame_update)
        
        if self._light_intervention:
            self._light_intervention.add_callback(self._on_light_change)
    
    def _on_status_update(self, status: FocusServiceStatus) -> None:
        if self._root is None:
            return
        
        self._root.after(0, lambda: self._update_status_display(status))
    
    def _update_status_display(self, status: FocusServiceStatus) -> None:
        fatigue_level = status.fatigue_status.level.value
        fatigue_score = status.fatigue_status.score
        
        if 'fatigue' in self._status_labels:
            label = self._status_labels['fatigue']
            label.config(text=f"{fatigue_level} ({fatigue_score:.2f})")
            
            if fatigue_level == 'severe':
                label.config(foreground='#e74c3c')
            elif fatigue_level == 'mild':
                label.config(foreground='#f39c12')
            else:
                label.config(foreground='#27ae60')
        
        distraction_level = status.gaze_status.level.value
        distraction_score = status.gaze_status.score
        
        if 'distraction' in self._status_labels:
            label = self._status_labels['distraction']
            label.config(text=f"{distraction_level} ({distraction_score:.2f})")
            
            if distraction_level == 'distracted':
                label.config(foreground='#e74c3c')
            elif distraction_level == 'slightly_distracted':
                label.config(foreground='#f39c12')
            else:
                label.config(foreground='#27ae60')
        
        if 'gaze' in self._status_labels:
            self._status_labels['gaze'].config(text=status.gaze_status.direction)
        
        if 'app' in self._status_labels:
            app_category = status.window_status.current_app_category.value
            self._status_labels['app'].config(text=app_category)
        
        if 'focus_score' in self._status_labels:
            score = status.overall_focus_score
            label = self._status_labels['focus_score']
            label.config(text=f"{score:.2f}")
            
            if score < 0.3:
                label.config(foreground='#e74c3c')
            elif score < 0.6:
                label.config(foreground='#f39c12')
            else:
                label.config(foreground='#27ae60')
    
    def _on_frame_update(self, frame) -> None:
        if self._root is None or not self._running:
            return
        
        self._current_frame = frame.copy()
    
    def _on_light_change(self, temp: int, rgb: tuple) -> None:
        if self._root is None:
            return
        
        hex_color = f'#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}'
        
        def update_ui():
            if self._color_indicator:
                self._color_indicator.config(bg=hex_color)
                self._color_indicator.config(
                    text=f"当前色温: {temp}K"
                )
            
            if self._color_temp_label:
                temp_name = self._get_temp_name(temp)
                self._color_temp_label.config(text=f"色温: {temp}K ({temp_name})")
        
        self._root.after(0, update_ui)
    
    def _get_temp_name(self, temp: int) -> str:
        if temp < 3500:
            return "暖黄"
        elif temp < 5500:
            return "自然白"
        elif temp < 7500:
            return "日光白"
        else:
            return "冷白"
    
    def _update_video(self) -> None:
        if self._root is None or not self._running:
            return
        
        if self._current_frame is not None:
            try:
                if hasattr(self, '_video_placeholder'):
                    self._video_placeholder.pack_forget()
                
                frame_rgb = cv2.cvtColor(self._current_frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                
                img.thumbnail((800, 500), Image.Resampling.LANCZOS)
                
                imgtk = ImageTk.PhotoImage(image=img)
                
                if self._video_label:
                    self._video_label.imgtk = imgtk
                    self._video_label.configure(image=imgtk)
                    
            except Exception as e:
                self._logger.debug(f"Video update error: {e}")
        
        self._after_id = self._root.after(33, self._update_video)
    
    def _toggle_monitoring(self) -> None:
        if self._service.is_running:
            self._stop_monitoring()
        else:
            self._start_monitoring()
    
    def _start_monitoring(self) -> None:
        if self._service.start():
            self._running = True
            self._update_video()
            
            if 'start' in self._control_buttons:
                self._control_buttons['start'].config(text="⏸ 停止监控")
            
            self._logger.info("Monitoring started via GUI")
        else:
            messagebox.showerror("错误", "无法启动监控服务")
    
    def _stop_monitoring(self) -> None:
        self._running = False
        
        if self._after_id:
            self._root.after_cancel(self._after_id)
            self._after_id = None
        
        self._service.stop()
        
        if 'start' in self._control_buttons:
            self._control_buttons['start'].config(text="▶ 开始监控")
        
        self._logger.info("Monitoring stopped via GUI")
    
    def _generate_heatmap(self) -> None:
        try:
            output_path = self._service.generate_heatmap()
            if output_path:
                messagebox.showinfo("成功", f"热力图已生成:\n{output_path}")
                self._open_file_location(output_path)
            else:
                messagebox.showwarning("警告", "未能生成热力图，请确保有记录的数据")
        except Exception as e:
            messagebox.showerror("错误", f"生成热力图失败: {e}")
    
    def _generate_report(self) -> None:
        try:
            output_path = self._service.generate_daily_report()
            if output_path:
                messagebox.showinfo("成功", f"日报已生成:\n{output_path}")
                self._open_file_location(output_path)
            else:
                messagebox.showwarning("警告", "未能生成日报，请确保有记录的数据")
        except Exception as e:
            messagebox.showerror("错误", f"生成日报失败: {e}")
    
    def _open_file_location(self, path: str) -> None:
        try:
            if sys.platform == 'win32':
                os.startfile(os.path.dirname(path))
        except Exception as e:
            self._logger.debug(f"Cannot open file location: {e}")
    
    def _show_settings(self) -> None:
        SettingsDialog(self._root, self._service)
    
    def _show_help(self) -> None:
        help_text = """桌面专注力伴侣 - 使用帮助

📋 功能说明:
• 面部检测: 实时检测面部关键点
• 疲劳检测: 分析眨眼频率和打哈欠
• 视线追踪: 判断视线方向和分心程度
• 窗口监控: 识别当前应用类型
• 柔性干预: 调整色温或播放白噪音
• 数据记录: 生成专注热力图和日报

💡 使用方法:
1. 点击「开始监控」启动所有功能
2. 系统会自动分析您的状态
3. 当检测到疲劳或分心时会进行柔性干预
4. 点击「生成热力图」查看专注时段
5. 点击「设置」调整各项参数

⚙️ 干预说明:
• 疲劳时: 暖色调光 + 雨声
• 分心时: 冷色调光 + 海浪声
"""
        messagebox.showinfo("帮助", help_text)
    
    def _on_closing(self) -> None:
        self._running = False
        
        if self._after_id:
            self._root.after_cancel(self._after_id)
        
        self._service.remove_status_callback(self._on_status_update)
        self._service.remove_frame_callback(self._on_frame_update)
        
        if self._light_intervention:
            self._light_intervention.remove_callback(self._on_light_change)
        
        self._service.stop()
        
        self._root.destroy()
    
    def run(self) -> None:
        if self._root is None:
            if not self.create():
                self._logger.error("Failed to create GUI")
                return
        
        self._root.mainloop()


class SettingsDialog:
    def __init__(self, parent, service):
        self._service = service
        self._config = service.config
        
        self._dialog = tk.Toplevel(parent)
        self._dialog.title("⚙ 设置")
        self._dialog.geometry("450x600")
        self._dialog.resizable(False, False)
        self._dialog.transient(parent)
        self._dialog.grab_set()
        
        self._create_ui()
    
    def _create_ui(self) -> None:
        main_frame = ttk.Frame(self._dialog, padding="15")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        self._create_intervention_section(main_frame)
        self._create_threshold_section(main_frame)
        self._create_sound_section(main_frame)
        self._create_buttons(main_frame)
    
    def _create_intervention_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="干预模式", padding="10")
        frame.pack(fill=tk.X, pady=5)
        
        self._intervention_var = tk.StringVar(value=self._config.intervention.mode)
        
        ttk.Radiobutton(
            frame, text="💡 仅灯光", 
            variable=self._intervention_var, value='light'
        ).pack(anchor=tk.W)
        
        ttk.Radiobutton(
            frame, text="🔊 仅声音", 
            variable=self._intervention_var, value='sound'
        ).pack(anchor=tk.W)
        
        ttk.Radiobutton(
            frame, text="💡+🔊 灯光+声音", 
            variable=self._intervention_var, value='both'
        ).pack(anchor=tk.W)
    
    def _create_threshold_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="干预阈值 (0-1)", padding="10")
        frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(frame, text="疲劳阈值:").pack(anchor=tk.W)
        
        fatigue_frame = ttk.Frame(frame)
        fatigue_frame.pack(fill=tk.X, pady=2)
        
        self._fatigue_var = tk.DoubleVar(value=self._config.fatigue.intervention_threshold)
        fatigue_scale = ttk.Scale(
            fatigue_frame, from_=0.1, to=1.0, 
            variable=self._fatigue_var, orient=tk.HORIZONTAL
        )
        fatigue_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self._fatigue_label = ttk.Label(
            fatigue_frame, text=f"{self._config.fatigue.intervention_threshold:.1f}",
            width=5
        )
        self._fatigue_label.pack(side=tk.RIGHT)
        
        def update_fatigue_label(*args):
            self._fatigue_label.config(text=f"{self._fatigue_var.get():.1f}")
        
        self._fatigue_var.trace('w', update_fatigue_label)
        
        ttk.Label(frame, text="分心阈值:").pack(anchor=tk.W, pady=(10, 0))
        
        distraction_frame = ttk.Frame(frame)
        distraction_frame.pack(fill=tk.X, pady=2)
        
        self._distraction_var = tk.DoubleVar(value=self._config.gaze.intervention_threshold)
        distraction_scale = ttk.Scale(
            distraction_frame, from_=0.1, to=1.0,
            variable=self._distraction_var, orient=tk.HORIZONTAL
        )
        distraction_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self._distraction_label = ttk.Label(
            distraction_frame, text=f"{self._config.gaze.intervention_threshold:.1f}",
            width=5
        )
        self._distraction_label.pack(side=tk.RIGHT)
        
        def update_distraction_label(*args):
            self._distraction_label.config(text=f"{self._distraction_var.get():.1f}")
        
        self._distraction_var.trace('w', update_distraction_label)
    
    def _create_sound_section(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="声音设置", padding="10")
        frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(frame, text="默认声音类型:").pack(anchor=tk.W)
        
        self._sound_var = tk.StringVar(value=self._config.sound.default_sound)
        sound_combo = ttk.Combobox(
            frame, textvariable=self._sound_var,
            values=['rain', 'ocean', 'wind', 'white_noise'],
            state='readonly', width=20
        )
        sound_combo.pack(anchor=tk.W, pady=2)
        
        ttk.Label(frame, text="音量 (0-1):").pack(anchor=tk.W, pady=(10, 0))
        
        volume_frame = ttk.Frame(frame)
        volume_frame.pack(fill=tk.X, pady=2)
        
        self._volume_var = tk.DoubleVar(value=self._config.sound.volume)
        volume_scale = ttk.Scale(
            volume_frame, from_=0.0, to=1.0,
            variable=self._volume_var, orient=tk.HORIZONTAL
        )
        volume_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        
        self._volume_label = ttk.Label(
            volume_frame, text=f"{self._config.sound.volume:.1f}",
            width=5
        )
        self._volume_label.pack(side=tk.RIGHT)
        
        def update_volume_label(*args):
            self._volume_label.config(text=f"{self._volume_var.get():.1f}")
        
        self._volume_var.trace('w', update_volume_label)
    
    def _create_buttons(self, parent: ttk.Frame) -> None:
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, pady=20)
        
        ttk.Button(
            button_frame, text="保存",
            command=self._save_settings
        ).pack(side=tk.RIGHT, padx=5)
        
        ttk.Button(
            button_frame, text="取消",
            command=self._dialog.destroy
        ).pack(side=tk.RIGHT)
    
    def _save_settings(self) -> None:
        self._config.intervention.mode = self._intervention_var.get()
        self._config.fatigue.intervention_threshold = self._fatigue_var.get()
        self._config.gaze.intervention_threshold = self._distraction_var.get()
        self._config.sound.default_sound = self._sound_var.get()
        self._config.sound.volume = self._volume_var.get()
        
        self._service.update_config(self._config)
        
        messagebox.showinfo("成功", "设置已保存")
        self._dialog.destroy()
