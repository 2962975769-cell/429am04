import os
import time
import threading
from typing import Any, Dict, List, Optional
from collections import deque
from datetime import datetime

from ..core import (
    IWindowMonitor,
    WindowStatus,
    AppCategory,
    WindowMonitorError,
    get_logger
)
from ..config import WindowMonitorConfig


class WindowsWindowMonitor(IWindowMonitor):
    def __init__(self, config: Optional[WindowMonitorConfig] = None):
        self._config = config or WindowMonitorConfig()
        self._logger = get_logger()
        
        self._current_window_title = ""
        self._current_process_name = ""
        self._current_app_category = AppCategory.UNKNOWN
        
        self._window_history: deque = deque(maxlen=60)
        self._category_history: deque = deque(maxlen=60)
        
        self._is_running = False
        self._monitor_thread: Optional[threading.Thread] = None
        
        self._win32gui = None
        self._win32process = None
        self._psutil = None
        self._platform = os.name
        
        self._setup_platform()
    
    def _setup_platform(self) -> None:
        if self._platform == 'nt':
            try:
                import win32gui
                import win32process
                import psutil
                self._win32gui = win32gui
                self._win32process = win32process
                self._psutil = psutil
                self._logger.info("Windows API loaded successfully")
            except ImportError as e:
                self._logger.warning(
                    f"Windows API not available: {e}. Window monitoring may be limited."
                )
        else:
            self._logger.warning(
                f"Window monitoring limited on platform: {self._platform}"
            )
    
    def initialize(self, config: Dict[str, Any]) -> None:
        self._config = WindowMonitorConfig.from_dict(config)
        self._logger.info("Window monitor initialized")
    
    def get_active_window_info(self) -> Dict[str, str]:
        if self._platform == 'nt' and self._win32gui and self._win32process and self._psutil:
            try:
                hwnd = self._win32gui.GetForegroundWindow()
                _, pid = self._win32process.GetWindowThreadProcessId(hwnd)
                
                process = self._psutil.Process(pid)
                process_name = process.name().lower()
                
                window_title = self._win32gui.GetWindowText(hwnd)
                
                return {
                    'window_title': window_title,
                    'process_name': process_name
                }
            except Exception as e:
                self._logger.debug(f"Failed to get window info: {e}")
        
        return {'window_title': '', 'process_name': ''}
    
    def categorize_app(self, process_name: str, window_title: str) -> AppCategory:
        process_lower = process_name.lower()
        title_lower = window_title.lower()
        
        for app in self._config.work_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return AppCategory.WORK
        
        for app in self._config.entertainment_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return AppCategory.ENTERTAINMENT
        
        for app in self._config.social_apps:
            if app.lower() in process_lower or app.lower() in title_lower:
                return AppCategory.SOCIAL
        
        return AppCategory.UNKNOWN
    
    def update(self) -> None:
        window_info = self.get_active_window_info()
        window_title = window_info.get('window_title', '')
        process_name = window_info.get('process_name', '')
        
        self._current_window_title = window_title
        self._current_process_name = process_name
        self._current_app_category = self.categorize_app(process_name, window_title)
        
        self._window_history.append({
            'timestamp': time.time(),
            'window_title': window_title,
            'process_name': process_name,
            'category': self._current_app_category
        })
        
        self._category_history.append(self._current_app_category)
    
    def get_app_category_stats(self) -> Dict[str, float]:
        if not self._category_history:
            return {}
        
        category_counts: Dict[AppCategory, int] = {}
        for category in self._category_history:
            category_counts[category] = category_counts.get(category, 0) + 1
        
        total = len(self._category_history)
        return {k.value: v/total for k, v in category_counts.items()}
    
    def get_focus_score(self) -> float:
        category_stats = self.get_app_category_stats()
        
        work_ratio = category_stats.get(AppCategory.WORK.value, 0)
        entertainment_ratio = category_stats.get(AppCategory.ENTERTAINMENT.value, 0)
        social_ratio = category_stats.get(AppCategory.SOCIAL.value, 0)
        
        focus_score = (work_ratio * 1.0 + 
                      (1 - entertainment_ratio) * 0.3 + 
                      (1 - social_ratio) * 0.2)
        
        return min(1.0, focus_score)
    
    def _monitor_loop(self) -> None:
        while self._is_running:
            try:
                self.update()
            except Exception as e:
                self._logger.warning(f"Window monitor loop error: {e}")
            time.sleep(self._config.update_interval)
    
    def start(self) -> None:
        if self._is_running:
            return
        
        self._is_running = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()
        self._logger.info("Window monitor started")
    
    def stop(self) -> None:
        self._is_running = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=2.0)
            self._monitor_thread = None
        self._logger.info("Window monitor stopped")
    
    def get_status(self) -> WindowStatus:
        return WindowStatus(
            current_window_title=self._current_window_title,
            current_process_name=self._current_process_name,
            current_app_category=self._current_app_category,
            app_category_stats=self.get_app_category_stats(),
            focus_score=self.get_focus_score()
        )
    
    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @property
    def current_category(self) -> AppCategory:
        return self._current_app_category


class DummyWindowMonitor(IWindowMonitor):
    def __init__(self, config: Optional[WindowMonitorConfig] = None):
        self._config = config or WindowMonitorConfig()
        self._logger = get_logger()
        self._is_running = False
        self._current_status = WindowStatus()
    
    def initialize(self, config: Dict[str, Any]) -> None:
        self._config = WindowMonitorConfig.from_dict(config)
        self._logger.info("Dummy window monitor initialized")
    
    def update(self) -> None:
        pass
    
    def get_status(self) -> WindowStatus:
        return self._current_status
    
    def start(self) -> None:
        self._is_running = True
        self._logger.info("Dummy window monitor started")
    
    def stop(self) -> None:
        self._is_running = False
        self._logger.info("Dummy window monitor stopped")
    
    @property
    def is_running(self) -> bool:
        return self._is_running


def create_window_monitor(config: Optional[WindowMonitorConfig] = None) -> IWindowMonitor:
    platform = os.name
    
    if platform == 'nt':
        try:
            return WindowsWindowMonitor(config)
        except Exception as e:
            get_logger().warning(f"Failed to create Windows monitor: {e}. Using dummy.")
    
    return DummyWindowMonitor(config)
