import threading
import time
from typing import Any, Dict, Optional, Callable, List
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

from ..core import (
    get_logger,
    get_event_bus,
    FatigueStatus,
    GazeStatus,
    WindowStatus,
    FocusRecord,
    InterventionType,
    FatigueLevel,
    DistractionLevel,
    AppCategory,
    IFaceDetector,
    IFatigueAnalyzer,
    IGazeAnalyzer,
    IWindowMonitor,
    IInterventionManager,
    IDataStore,
    EventPriority
)
from ..config import AppConfig
from ..detection import DlibFaceDetector, CameraManager
from ..analysis import FatigueAnalyzerService, GazeAnalyzerService
from ..monitoring import create_window_monitor
from ..intervention import (
    LightIntervention,
    SoundIntervention,
    InterventionManagerService
)
from ..storage import CSVDataStore, DataLoggingService


class FocusServiceState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"


@dataclass
class FocusServiceStatus:
    state: FocusServiceState
    fatigue_status: FatigueStatus
    gaze_status: GazeStatus
    window_status: WindowStatus
    intervention_active: bool
    intervention_type: Optional[InterventionType]
    overall_focus_score: float
    timestamp: datetime


class FocusService:
    def __init__(self, config: Optional[AppConfig] = None):
        self._config = config or AppConfig()
        self._logger = get_logger()
        self._event_bus = get_event_bus()
        
        self._state = FocusServiceState.STOPPED
        self._running = False
        self._monitor_thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        
        self._camera_manager: Optional[CameraManager] = None
        self._face_detector: Optional[DlibFaceDetector] = None
        self._fatigue_analyzer: Optional[FatigueAnalyzerService] = None
        self._gaze_analyzer: Optional[GazeAnalyzerService] = None
        self._window_monitor: Optional[IWindowMonitor] = None
        self._intervention_manager: Optional[InterventionManagerService] = None
        self._data_logging_service: Optional[DataLoggingService] = None
        
        self._current_frame = None
        self._last_detection: Dict[str, Any] = {}
        self._last_landmarks_analysis: Dict[str, Any] = {}
        
        self._status_callbacks: List[Callable[[FocusServiceStatus], None]] = []
        self._frame_callbacks: List[Callable[[Any], None]] = []
    
    def initialize(self) -> bool:
        with self._lock:
            if self._state != FocusServiceState.STOPPED:
                self._logger.warning("Service already initialized")
                return True
            
            self._state = FocusServiceState.STARTING
            self._logger.info("Initializing Focus Service...")
            
            try:
                self._camera_manager = CameraManager(self._config.camera)
                self._face_detector = DlibFaceDetector(self._config.face_detection)
                
                self._fatigue_analyzer = FatigueAnalyzerService(self._config.fatigue)
                self._gaze_analyzer = GazeAnalyzerService(self._config.gaze)
                
                self._window_monitor = create_window_monitor(self._config.window_monitor)
                
                self._intervention_manager = InterventionManagerService(self._config.intervention)
                
                light_intervention = LightIntervention(self._config.light)
                sound_intervention = SoundIntervention(self._config.sound)
                
                self._intervention_manager.register_intervention(light_intervention)
                self._intervention_manager.register_intervention(sound_intervention)
                
                data_store = CSVDataStore(self._config.data_logging)
                self._data_logging_service = DataLoggingService(
                    data_store, 
                    config=self._config.data_logging
                )
                
                self._setup_event_listeners()
                
                self._logger.info("Focus Service initialized successfully")
                return True
                
            except Exception as e:
                self._logger.error(f"Failed to initialize Focus Service: {e}")
                self._state = FocusServiceState.STOPPED
                return False
    
    def _setup_event_listeners(self) -> None:
        pass
    
    def start(self) -> bool:
        with self._lock:
            if self._state == FocusServiceState.RUNNING:
                self._logger.warning("Service already running")
                return True
            
            if self._state == FocusServiceState.STOPPED:
                if not self.initialize():
                    return False
            
            self._state = FocusServiceState.STARTING
            self._logger.info("Starting Focus Service...")
            
            try:
                self._camera_manager.start()
                
                try:
                    self._face_detector.initialize()
                except Exception as e:
                    self._logger.warning(f"Face detector initialization failed: {e}")
                
                self._window_monitor.start()
                
                self._running = True
                self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
                self._monitor_thread.start()
                
                self._state = FocusServiceState.RUNNING
                self._event_bus.publish('service_started', {'timestamp': datetime.now().isoformat()})
                
                self._logger.info("Focus Service started successfully")
                return True
                
            except Exception as e:
                self._logger.error(f"Failed to start Focus Service: {e}")
                self._state = FocusServiceState.STOPPED
                return False
    
    def stop(self) -> bool:
        with self._lock:
            if self._state == FocusServiceState.STOPPED:
                return True
            
            self._state = FocusServiceState.STOPPING
            self._logger.info("Stopping Focus Service...")
            
            self._running = False
            
            if self._monitor_thread:
                self._monitor_thread.join(timeout=3.0)
                self._monitor_thread = None
            
            if self._intervention_manager:
                self._intervention_manager.stop_intervention()
            
            if self._window_monitor:
                self._window_monitor.stop()
            
            if self._camera_manager:
                self._camera_manager.stop()
            
            if self._face_detector:
                self._face_detector.release()
            
            self._state = FocusServiceState.STOPPED
            self._event_bus.publish('service_stopped', {'timestamp': datetime.now().isoformat()})
            
            self._logger.info("Focus Service stopped")
            return True
    
    def pause(self) -> bool:
        with self._lock:
            if self._state != FocusServiceState.RUNNING:
                return False
            
            self._state = FocusServiceState.PAUSED
            self._event_bus.publish('service_paused', {'timestamp': datetime.now().isoformat()})
            self._logger.info("Focus Service paused")
            return True
    
    def resume(self) -> bool:
        with self._lock:
            if self._state != FocusServiceState.PAUSED:
                return False
            
            self._state = FocusServiceState.RUNNING
            self._event_bus.publish('service_resumed', {'timestamp': datetime.now().isoformat()})
            self._logger.info("Focus Service resumed")
            return True
    
    def _monitor_loop(self) -> None:
        frame_count = 0
        
        while self._running:
            try:
                if self._state == FocusServiceState.PAUSED:
                    time.sleep(0.1)
                    continue
                
                frame = self._camera_manager.read_frame() if self._camera_manager else None
                
                if frame is not None:
                    self._current_frame = frame.copy()
                    
                    if self._face_detector and self._face_detector.is_initialized:
                        detection = self._face_detector.detect(frame)
                        self._last_detection = detection
                        
                        if detection.get('face_count', 0) > 0:
                            landmarks = self._face_detector.get_landmarks(frame, detection)
                            
                            if landmarks is not None:
                                analysis = self._face_detector.analyze_landmarks(landmarks)
                                self._last_landmarks_analysis = analysis
                                
                                frame = self._face_detector.draw_landmarks_on_frame(frame, landmarks, analysis)
                                
                                if self._fatigue_analyzer:
                                    self._fatigue_analyzer.update(analysis)
                                
                                if self._gaze_analyzer:
                                    self._gaze_analyzer.update(
                                        landmarks,
                                        analysis.get('gaze_direction', 'center'),
                                        analysis.get('is_looking_away', False)
                                    )
                                
                                self._check_intervention()
                                
                                frame_count += 1
                    
                    self._notify_frame_callbacks(frame)
                    
                    if self._window_monitor and self._data_logging_service:
                        window_status = self._window_monitor.get_status()
                        fatigue_status = self._fatigue_analyzer.get_status() if self._fatigue_analyzer else FatigueStatus()
                        gaze_status = self._gaze_analyzer.get_status() if self._gaze_analyzer else GazeStatus()
                        
                        self._data_logging_service.log(
                            fatigue_status=fatigue_status,
                            gaze_status=gaze_status,
                            window_status=window_status
                        )
                        
                        self._notify_status_callbacks()
                
                time.sleep(0.033)
                
            except Exception as e:
                self._logger.error(f"Error in monitor loop: {e}")
                time.sleep(1.0)
    
    def _check_intervention(self) -> None:
        if not self._intervention_manager:
            return
        
        if self._intervention_manager.is_intervention_active:
            return
        
        fatigue_status = self._fatigue_analyzer.get_status() if self._fatigue_analyzer else FatigueStatus()
        gaze_status = self._gaze_analyzer.get_status() if self._gaze_analyzer else GazeStatus()
        
        fatigue_threshold = self._config.fatigue.intervention_threshold
        distraction_threshold = self._config.gaze.intervention_threshold
        
        if fatigue_status.score >= fatigue_threshold:
            self._intervention_manager.start_intervention(InterventionType.FATIGUE)
            self._event_bus.publish(
                'intervention_triggered',
                {'type': 'fatigue', 'score': fatigue_status.score}
            )
        elif gaze_status.score >= distraction_threshold:
            self._intervention_manager.start_intervention(InterventionType.DISTRACTION)
            self._event_bus.publish(
                'intervention_triggered',
                {'type': 'distraction', 'score': gaze_status.score}
            )
    
    def _notify_status_callbacks(self) -> None:
        status = self.get_status()
        for callback in self._status_callbacks:
            try:
                callback(status)
            except Exception as e:
                self._logger.warning(f"Status callback error: {e}")
    
    def _notify_frame_callbacks(self, frame) -> None:
        for callback in self._frame_callbacks:
            try:
                callback(frame)
            except Exception as e:
                self._logger.warning(f"Frame callback error: {e}")
    
    def get_status(self) -> FocusServiceStatus:
        with self._lock:
            fatigue_status = self._fatigue_analyzer.get_status() if self._fatigue_analyzer else FatigueStatus()
            gaze_status = self._gaze_analyzer.get_status() if self._gaze_analyzer else GazeStatus()
            window_status = self._window_monitor.get_status() if self._window_monitor else WindowStatus()
            
            intervention_status = self._intervention_manager.get_status() if self._intervention_manager else {}
            
            overall_score = self._calculate_overall_focus_score(
                fatigue_status,
                gaze_status,
                window_status
            )
            
            intervention_type = intervention_status.get('intervention_type')
            if intervention_type:
                intervention_type = InterventionType(intervention_type)
            
            return FocusServiceStatus(
                state=self._state,
                fatigue_status=fatigue_status,
                gaze_status=gaze_status,
                window_status=window_status,
                intervention_active=intervention_status.get('is_active', False),
                intervention_type=intervention_type,
                overall_focus_score=overall_score,
                timestamp=datetime.now()
            )
    
    def _calculate_overall_focus_score(self,
                                        fatigue_status: FatigueStatus,
                                        gaze_status: GazeStatus,
                                        window_status: WindowStatus) -> float:
        fatigue_penalty = fatigue_status.score * 0.3
        distraction_penalty = gaze_status.score * 0.3
        app_score = window_status.focus_score * 0.4
        
        overall_score = max(0.0, min(1.0, app_score - fatigue_penalty - distraction_penalty))
        return overall_score
    
    def add_status_callback(self, callback: Callable[[FocusServiceStatus], None]) -> None:
        self._status_callbacks.append(callback)
    
    def remove_status_callback(self, callback: Callable[[FocusServiceStatus], None]) -> None:
        if callback in self._status_callbacks:
            self._status_callbacks.remove(callback)
    
    def add_frame_callback(self, callback: Callable[[Any], None]) -> None:
        self._frame_callbacks.append(callback)
    
    def remove_frame_callback(self, callback: Callable[[Any], None]) -> None:
        if callback in self._frame_callbacks:
            self._frame_callbacks.remove(callback)
    
    def generate_heatmap(self, date=None) -> Optional[str]:
        if self._data_logging_service:
            return self._data_logging_service.generate_heatmap(date)
        return None
    
    def generate_daily_report(self, date=None) -> Optional[str]:
        if self._data_logging_service:
            return self._data_logging_service.generate_daily_report(date)
        return None
    
    def get_light_intervention(self) -> Optional[LightIntervention]:
        if self._intervention_manager:
            return self._intervention_manager.get_intervention('light')
        return None
    
    @property
    def state(self) -> FocusServiceState:
        return self._state
    
    @property
    def is_running(self) -> bool:
        return self._state == FocusServiceState.RUNNING
    
    @property
    def config(self) -> AppConfig:
        return self._config
    
    def update_config(self, config: AppConfig) -> None:
        self._config = config
        
        if self._fatigue_analyzer:
            self._fatigue_analyzer.initialize(config.fatigue.to_dict())
        
        if self._gaze_analyzer:
            self._gaze_analyzer.initialize(config.gaze.to_dict())
        
        if self._intervention_manager:
            self._intervention_manager.update_config(config.intervention.to_dict())
