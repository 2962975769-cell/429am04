import os
import time
import threading
from collections import deque

class WindowMonitor:
    def __init__(self, work_apps=None, entertainment_apps=None, social_apps=None):
        self.work_apps = work_apps or []
        self.entertainment_apps = entertainment_apps or []
        self.social_apps = social_apps or []
        
        self.current_window_title = ""
        self.current_process_name = ""
        self.current_app_category = "unknown"
        
        self.window_history = deque(maxlen=60)
        self.category_history = deque(maxlen=60)
        
        self.is_running = False
        self.monitor_thread = None
        self.update_interval = 1.0
        
        self._setup_platform()
    
    def _setup_platform(self):
        self.platform = os.name
        
        if self.platform == 'nt':
            try:
                import win32gui
                import win32process
                import psutil
                self.win32gui = win32gui
                self.win32process = win32process
                self.psutil = psutil
            except ImportError:
                print("Warning: pywin32 or psutil not installed. Window monitoring may not work properly.")
                self.win32gui = None
                self.win32process = None
                self.psutil = None
        else:
            print(f"Warning: Window monitoring not fully supported on {self.platform}")
            self.win32gui = None
            self.win32process = None
            self.psutil = None
    
    def get_active_window_info(self):
        if self.platform == 'nt' and self.win32gui and self.win32process and self.psutil:
            try:
                hwnd = self.win32gui.GetForegroundWindow()
                _, pid = self.win32process.GetWindowThreadProcessId(hwnd)
                
                process = self.psutil.Process(pid)
                process_name = process.name().lower()
                
                window_title = self.win32gui.GetWindowText(hwnd)
                
                return window_title, process_name
            except Exception as e:
                print(f"Error getting window info: {e}")
                return "", ""
        else:
            return "", ""
    
    def categorize_app(self, process_name, window_title):
        process_lower = process_name.lower()
        title_lower = window_title.lower()
        
        for app in self.work_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return "work"
        
        for app in self.entertainment_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return "entertainment"
        
        for app in self.social_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return "social"
        
        return "unknown"
    
    def update(self):
        window_title, process_name = self.get_active_window_info()
        
        self.current_window_title = window_title
        self.current_process_name = process_name
        self.current_app_category = self.categorize_app(process_name, window_title)
        
        self.window_history.append({
            'timestamp': time.time(),
            'window_title': window_title,
            'process_name': process_name,
            'category': self.current_app_category
        })
        
        self.category_history.append(self.current_app_category)
    
    def get_app_category_stats(self):
        if not self.category_history:
            return {}
        
        category_counts = {}
        for category in self.category_history:
            category_counts[category] = category_counts.get(category, 0) + 1
        
        total = len(self.category_history)
        category_ratios = {k: v/total for k, v in category_counts.items()}
        
        return category_ratios
    
    def is_work_app_active(self):
        return self.current_app_category == "work"
    
    def is_entertainment_app_active(self):
        return self.current_app_category == "entertainment"
    
    def is_social_app_active(self):
        return self.current_app_category == "social"
    
    def get_focus_score(self):
        category_ratios = self.get_app_category_stats()
        
        work_ratio = category_ratios.get('work', 0)
        entertainment_ratio = category_ratios.get('entertainment', 0)
        social_ratio = category_ratios.get('social', 0)
        
        focus_score = (work_ratio * 1.0 + 
                      (1 - entertainment_ratio) * 0.3 + 
                      (1 - social_ratio) * 0.2)
        
        return min(1.0, focus_score)
    
    def _monitor_loop(self):
        while self.is_running:
            self.update()
            time.sleep(self.update_interval)
    
    def start(self):
        if not self.is_running:
            self.is_running = True
            self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
            self.monitor_thread.start()
    
    def stop(self):
        self.is_running = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
            self.monitor_thread = None
    
    def get_status(self):
        return {
            'current_window_title': self.current_window_title,
            'current_process_name': self.current_process_name,
            'current_app_category': self.current_app_category,
            'app_category_stats': self.get_app_category_stats(),
            'focus_score': self.get_focus_score()
        }
