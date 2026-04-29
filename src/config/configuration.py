from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional, Type, TypeVar, get_type_hints
from datetime import datetime
from pathlib import Path
import os
import json
import configparser

from ..core import ConfigError, get_logger

T = TypeVar('T')


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    flip: bool = True
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'CameraConfig':
        return cls(
            index=data.get('camera_index', 0),
            width=data.get('camera_width', 640),
            height=data.get('camera_height', 480),
            fps=data.get('camera_fps', 30),
            flip=data.get('camera_flip', True)
        )


@dataclass
class FaceDetectionConfig:
    shape_predictor_path: str = "models/shape_predictor_68_face_landmarks.dat"
    upsample_num_times: int = 0
    min_face_size: int = 80
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FaceDetectionConfig':
        return cls(
            shape_predictor_path=data.get('shape_predictor_path', "models/shape_predictor_68_face_landmarks.dat"),
            upsample_num_times=data.get('upsample_num_times', 0),
            min_face_size=data.get('min_face_size', 80)
        )


@dataclass
class FatigueConfig:
    eye_ar_thresh: float = 0.3
    eye_ar_consec_frames: int = 3
    mouth_ar_thresh: float = 0.5
    yawn_duration_threshold: float = 2.0
    intervention_threshold: float = 0.6
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FatigueConfig':
        return cls(
            eye_ar_thresh=data.get('eye_ar_thresh', 0.3),
            eye_ar_consec_frames=data.get('eye_ar_consec_frames', 3),
            mouth_ar_thresh=data.get('mouth_ar_thresh', 0.5),
            yawn_duration_threshold=data.get('yawn_duration_threshold', 2.0),
            intervention_threshold=data.get('fatigue_intervention_threshold', 0.6)
        )


@dataclass
class GazeConfig:
    gaze_away_threshold: float = 5.0
    distraction_threshold: float = 10.0
    left_threshold: float = -0.15
    right_threshold: float = 0.15
    intervention_threshold: float = 0.6
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GazeConfig':
        return cls(
            gaze_away_threshold=data.get('gaze_away_threshold', 5.0),
            distraction_threshold=data.get('distraction_threshold', 10.0),
            left_threshold=data.get('gaze_left_threshold', -0.15),
            right_threshold=data.get('gaze_right_threshold', 0.15),
            intervention_threshold=data.get('distraction_intervention_threshold', 0.6)
        )


@dataclass
class WindowMonitorConfig:
    work_apps: List[str] = field(default_factory=lambda: [
        'code', 'editor', 'ide', 'terminal', 'shell', 'cmd', 'powershell',
        'excel', 'word', 'powerpoint', 'outlook'
    ])
    entertainment_apps: List[str] = field(default_factory=lambda: [
        'game', 'steam', 'video', 'movie', 'music', 'spotify', 'netflix', 'youtube'
    ])
    social_apps: List[str] = field(default_factory=lambda: [
        'wechat', 'qq', 'whatsapp', 'telegram', 'discord', 'slack'
    ])
    update_interval: float = 1.0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'WindowMonitorConfig':
        work_apps = data.get('work_apps', '')
        if isinstance(work_apps, str):
            work_apps = [item.strip() for item in work_apps.split(',')]
        
        entertainment_apps = data.get('entertainment_apps', '')
        if isinstance(entertainment_apps, str):
            entertainment_apps = [item.strip() for item in entertainment_apps.split(',')]
        
        social_apps = data.get('social_apps', '')
        if isinstance(social_apps, str):
            social_apps = [item.strip() for item in social_apps.split(',')]
        
        return cls(
            work_apps=work_apps,
            entertainment_apps=entertainment_apps,
            social_apps=social_apps,
            update_interval=data.get('window_update_interval', 1.0)
        )


@dataclass
class LightConfig:
    default_temp: int = 6500
    min_temp: int = 2700
    max_temp: int = 10000
    warm_temp: int = 3000
    cool_temp: int = 8000
    transition_duration: float = 3.0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LightConfig':
        return cls(
            default_temp=data.get('light_color_temp', 6500),
            min_temp=data.get('light_min_temp', 2700),
            max_temp=data.get('light_max_temp', 10000),
            warm_temp=data.get('light_color_temp_low', 3000),
            cool_temp=data.get('light_color_temp_high', 8000),
            transition_duration=data.get('light_transition_duration', 3.0)
        )


@dataclass
class SoundConfig:
    volume: float = 0.3
    default_sound: str = "rain"
    fatigue_sound: str = "rain"
    distraction_sound: str = "ocean"
    available_sounds: List[str] = field(default_factory=lambda: [
        'rain', 'ocean', 'wind', 'white_noise'
    ])
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SoundConfig':
        available = data.get('available_sounds', '')
        if isinstance(available, str):
            available = [item.strip() for item in available.split(',')]
        if not available:
            available = ['rain', 'ocean', 'wind', 'white_noise']
        
        return cls(
            volume=data.get('sound_volume', 0.3),
            default_sound=data.get('sound_type', 'rain'),
            fatigue_sound=data.get('fatigue_sound_type', 'rain'),
            distraction_sound=data.get('distraction_sound_type', 'ocean'),
            available_sounds=available
        )


@dataclass
class InterventionConfig:
    mode: str = "both"
    enabled: bool = True
    cooldown_period: float = 60.0
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InterventionConfig':
        return cls(
            mode=data.get('intervention_mode', 'both'),
            enabled=data.get('intervention_enabled', True),
            cooldown_period=data.get('intervention_cooldown', 60.0)
        )


@dataclass
class DataLoggingConfig:
    log_path: str = "data/focus_log.csv"
    heatmap_path: str = "data/focus_heatmap.png"
    report_path: str = "data/daily_report.png"
    log_interval: float = 10.0
    days_to_keep: int = 30
    auto_save: bool = True
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DataLoggingConfig':
        return cls(
            log_path=data.get('data_log_path', "data/focus_log.csv"),
            heatmap_path=data.get('heatmap_path', "data/focus_heatmap.png"),
            report_path=data.get('report_path', "data/daily_report.png"),
            log_interval=data.get('log_interval', 10.0),
            days_to_keep=data.get('days_to_keep', 30),
            auto_save=data.get('auto_save', True)
        )


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    face_detection: FaceDetectionConfig = field(default_factory=FaceDetectionConfig)
    fatigue: FatigueConfig = field(default_factory=FatigueConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    window_monitor: WindowMonitorConfig = field(default_factory=WindowMonitorConfig)
    light: LightConfig = field(default_factory=LightConfig)
    sound: SoundConfig = field(default_factory=SoundConfig)
    intervention: InterventionConfig = field(default_factory=InterventionConfig)
    data_logging: DataLoggingConfig = field(default_factory=DataLoggingConfig)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AppConfig':
        return cls(
            camera=CameraConfig.from_dict(data),
            face_detection=FaceDetectionConfig.from_dict(data),
            fatigue=FatigueConfig.from_dict(data),
            gaze=GazeConfig.from_dict(data),
            window_monitor=WindowMonitorConfig.from_dict(data),
            light=LightConfig.from_dict(data),
            sound=SoundConfig.from_dict(data),
            intervention=InterventionConfig.from_dict(data),
            data_logging=DataLoggingConfig.from_dict(data)
        )
    
    def to_dict(self) -> Dict[str, Any]:
        result = {}
        
        for field_name in fields(self):
            field_value = getattr(self, field_name.name)
            if hasattr(field_value, '__dict__'):
                result[field_name.name] = field_value.__dict__.copy()
            else:
                result[field_name.name] = field_value
        
        return result


class ConfigLoader:
    def __init__(self, config_dir: Optional[str] = None):
        self._logger = get_logger()
        self._config_dir = Path(config_dir) if config_dir else self._get_default_config_dir()
        self._config_cache: Dict[str, Any] = {}
        self._last_load_time: Optional[datetime] = None
    
    @staticmethod
    def _get_default_config_dir() -> Path:
        base_dir = Path(__file__).parent.parent.parent
        return base_dir / "config"
    
    def load(self, config_file: Optional[str] = None) -> AppConfig:
        if config_file:
            config_path = Path(config_file)
        else:
            config_path = self._config_dir / "config.ini"
        
        if not config_path.exists():
            self._logger.warning(f"Config file not found: {config_path}. Using defaults.")
            return AppConfig()
        
        try:
            config_data = self._parse_config(config_path)
            self._config_cache = config_data
            self._last_load_time = datetime.now()
            
            self._logger.info(f"Config loaded from: {config_path}")
            return AppConfig.from_dict(config_data)
            
        except Exception as e:
            raise ConfigError(
                f"Failed to load config from {config_path}",
                original_error=e,
                context={'config_path': str(config_path)}
            )
    
    def _parse_config(self, config_path: Path) -> Dict[str, Any]:
        suffix = config_path.suffix.lower()
        
        if suffix == '.ini':
            return self._parse_ini(config_path)
        elif suffix == '.json':
            return self._parse_json(config_path)
        elif suffix in ('.yaml', '.yml'):
            return self._parse_yaml(config_path)
        else:
            self._logger.warning(f"Unknown config format: {suffix}. Trying INI.")
            return self._parse_ini(config_path)
    
    def _parse_ini(self, config_path: Path) -> Dict[str, Any]:
        parser = configparser.ConfigParser()
        parser.read(config_path, encoding='utf-8')
        
        result = {}
        
        for section in parser.sections():
            for key, value in parser.items(section):
                result[key] = self._parse_value(value)
        
        if 'DEFAULT' in parser:
            for key, value in parser.items('DEFAULT'):
                if key not in result:
                    result[key] = self._parse_value(value)
        
        return result
    
    def _parse_json(self, config_path: Path) -> Dict[str, Any]:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    def _parse_yaml(self, config_path: Path) -> Dict[str, Any]:
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        except ImportError:
            self._logger.warning("PyYAML not installed. Falling back to JSON.")
            return {}
    
    def _parse_value(self, value: str) -> Any:
        if value.lower() == 'true':
            return True
        if value.lower() == 'false':
            return False
        if value.lower() == 'none':
            return None
        
        try:
            return int(value)
        except ValueError:
            pass
        
        try:
            return float(value)
        except ValueError:
            pass
        
        return value
    
    def save(self, config: AppConfig, config_file: Optional[str] = None) -> None:
        if config_file:
            config_path = Path(config_file)
        else:
            config_path = self._config_dir / "config.ini"
        
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            config_data = config.to_dict()
            
            parser = configparser.ConfigParser()
            parser['DEFAULT'] = {}
            
            for section, section_data in config_data.items():
                if isinstance(section_data, dict):
                    for key, value in section_data.items():
                        if isinstance(value, list):
                            value = ', '.join(str(v) for v in value)
                        elif not isinstance(value, (str, int, float, bool)):
                            value = str(value)
                        parser['DEFAULT'][key] = str(value)
            
            with open(config_path, 'w', encoding='utf-8') as f:
                parser.write(f)
            
            self._logger.info(f"Config saved to: {config_path}")
            
        except Exception as e:
            raise ConfigError(
                f"Failed to save config to {config_path}",
                original_error=e,
                context={'config_path': str(config_path)}
            )
    
    def get_cached(self) -> Optional[Dict[str, Any]]:
        return self._config_cache.copy() if self._config_cache else None
    
    def refresh(self) -> AppConfig:
        return self.load()


_global_config_loader: Optional[ConfigLoader] = None
_global_config: Optional[AppConfig] = None


def get_config_loader() -> ConfigLoader:
    global _global_config_loader
    if _global_config_loader is None:
        _global_config_loader = ConfigLoader()
    return _global_config_loader


def get_config() -> AppConfig:
    global _global_config
    if _global_config is None:
        loader = get_config_loader()
        _global_config = loader.load()
    return _global_config


def set_config(config: AppConfig) -> None:
    global _global_config
    _global_config = config


def reload_config() -> AppConfig:
    global _global_config
    loader = get_config_loader()
    _global_config = loader.load()
    return _global_config
