from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class InterventionType(Enum):
    FATIGUE = "fatigue"
    DISTRACTION = "distraction"
    CUSTOM = "custom"


class FatigueLevel(Enum):
    NORMAL = "normal"
    MILD = "mild"
    SEVERE = "severe"


class DistractionLevel(Enum):
    FOCUSED = "focused"
    SLIGHTLY_DISTRACTED = "slightly_distracted"
    DISTRACTED = "distracted"


class AppCategory(Enum):
    WORK = "work"
    ENTERTAINMENT = "entertainment"
    SOCIAL = "social"
    UNKNOWN = "unknown"


@dataclass
class FatigueStatus:
    score: float = 0.0
    level: FatigueLevel = FatigueLevel.NORMAL
    total_blinks: int = 0
    total_yawns: int = 0
    avg_ear: float = 0.0
    avg_mar: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'score': self.score,
            'level': self.level.value,
            'total_blinks': self.total_blinks,
            'total_yawns': self.total_yawns,
            'avg_ear': self.avg_ear,
            'avg_mar': self.avg_mar,
            **self.metadata
        }


@dataclass
class GazeStatus:
    score: float = 0.0
    level: DistractionLevel = DistractionLevel.FOCUSED
    direction: str = "center"
    is_looking_away: bool = False
    total_gaze_away_count: int = 0
    total_gaze_away_duration: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'score': self.score,
            'level': self.level.value,
            'direction': self.direction,
            'is_looking_away': self.is_looking_away,
            'total_gaze_away_count': self.total_gaze_away_count,
            'total_gaze_away_duration': self.total_gaze_away_duration,
            **self.metadata
        }


@dataclass
class WindowStatus:
    current_window_title: str = ""
    current_process_name: str = ""
    current_app_category: AppCategory = AppCategory.UNKNOWN
    app_category_stats: Dict[str, float] = field(default_factory=dict)
    focus_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'current_window_title': self.current_window_title,
            'current_process_name': self.current_process_name,
            'current_app_category': self.current_app_category.value,
            'app_category_stats': self.app_category_stats,
            'focus_score': self.focus_score,
            **self.metadata
        }


@dataclass
class FocusRecord:
    timestamp: datetime = field(default_factory=datetime.now)
    fatigue_status: Optional[FatigueStatus] = None
    gaze_status: Optional[GazeStatus] = None
    window_status: Optional[WindowStatus] = None
    overall_focus_score: float = 0.0
    tags: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp.isoformat(),
            'fatigue_status': self.fatigue_status.to_dict() if self.fatigue_status else None,
            'gaze_status': self.gaze_status.to_dict() if self.gaze_status else None,
            'window_status': self.window_status.to_dict() if self.window_status else None,
            'overall_focus_score': self.overall_focus_score,
            'tags': self.tags
        }


@runtime_checkable
class IIntervention(Protocol):
    @property
    def name(self) -> str: ...
    
    @property
    def is_active(self) -> bool: ...
    
    def start(self, intervention_type: InterventionType, **kwargs) -> None: ...
    
    def stop(self) -> None: ...
    
    def get_status(self) -> Dict[str, Any]: ...
    
    def update_config(self, config: Dict[str, Any]) -> None: ...


@runtime_checkable
class IDataStore(Protocol):
    def save_record(self, record: FocusRecord) -> bool: ...
    
    def get_records(self, start_time: Optional[datetime] = None, 
                     end_time: Optional[datetime] = None,
                     **filters) -> List[FocusRecord]: ...
    
    def get_daily_stats(self, date: Optional[datetime] = None) -> Dict[str, Any]: ...
    
    def get_hourly_stats(self, date: Optional[datetime] = None) -> Dict[int, Dict[str, Any]]: ...
    
    def clear_old_records(self, days_to_keep: int = 30) -> int: ...


@runtime_checkable
class IObserver(Protocol):
    def update(self, event_type: str, data: Dict[str, Any]) -> None: ...


@runtime_checkable
class IObservable(Protocol):
    def subscribe(self, observer: IObserver) -> None: ...
    
    def unsubscribe(self, observer: IObserver) -> None: ...
    
    def notify(self, event_type: str, data: Dict[str, Any]) -> None: ...


class IFaceDetector(ABC):
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> bool: ...
    
    @abstractmethod
    def detect(self, frame) -> Dict[str, Any]: ...
    
    @abstractmethod
    def get_landmarks(self, frame, detection) -> Any: ...
    
    @abstractmethod
    def release(self) -> None: ...
    
    @property
    @abstractmethod
    def is_initialized(self) -> bool: ...


class IFatigueAnalyzer(ABC):
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> None: ...
    
    @abstractmethod
    def update(self, landmarks: Any) -> FatigueStatus: ...
    
    @abstractmethod
    def reset(self) -> None: ...
    
    @abstractmethod
    def get_status(self) -> FatigueStatus: ...


class IGazeAnalyzer(ABC):
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> None: ...
    
    @abstractmethod
    def update(self, landmarks: Any, gaze_direction: str, 
               is_looking_away: bool) -> GazeStatus: ...
    
    @abstractmethod
    def reset(self) -> None: ...
    
    @abstractmethod
    def get_status(self) -> GazeStatus: ...


class IWindowMonitor(ABC):
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> None: ...
    
    @abstractmethod
    def start(self) -> None: ...
    
    @abstractmethod
    def stop(self) -> None: ...
    
    @abstractmethod
    def update(self) -> None: ...
    
    @abstractmethod
    def get_status(self) -> WindowStatus: ...
    
    @property
    @abstractmethod
    def is_running(self) -> bool: ...


class IInterventionManager(IObservable, Protocol):
    def register_intervention(self, intervention: IIntervention) -> None: ...
    
    def unregister_intervention(self, name: str) -> bool: ...
    
    def get_intervention(self, name: str) -> Optional[IIntervention]: ...
    
    def start_intervention(self, intervention_type: InterventionType, 
                           intervention_names: Optional[List[str]] = None) -> None: ...
    
    def stop_intervention(self) -> None: ...
    
    @property
    def is_intervention_active(self) -> bool: ...
    
    def get_status(self) -> Dict[str, Any]: ...
