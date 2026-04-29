import time
from typing import Any, Dict, Optional
from collections import deque
from datetime import datetime

import numpy as np

from ..core import (
    IFatigueAnalyzer,
    IGazeAnalyzer,
    FatigueStatus,
    GazeStatus,
    FatigueLevel,
    DistractionLevel,
    get_logger
)
from ..config import FatigueConfig, GazeConfig


class FatigueAnalyzerService(IFatigueAnalyzer):
    def __init__(self, config: Optional[FatigueConfig] = None):
        self._config = config or FatigueConfig()
        self._logger = get_logger()
        
        self._blink_counter = 0
        self._total_blinks = 0
        self._closed_eye_start_time: Optional[float] = None
        self._yawn_start_time: Optional[float] = None
        self._total_yawns = 0
        
        self._ear_history: deque = deque(maxlen=60)
        self._mar_history: deque = deque(maxlen=60)
        
        self._current_status = FatigueStatus()
        self._is_initialized = False
    
    def initialize(self, config: Dict[str, Any]) -> None:
        self._config = FatigueConfig.from_dict(config)
        self.reset()
        self._is_initialized = True
        self._logger.info("Fatigue analyzer initialized")
    
    def update(self, landmarks_info: Dict[str, Any]) -> FatigueStatus:
        ear = landmarks_info.get('ear', 0.0)
        mar = landmarks_info.get('mar', 0.0)
        is_closed_eye = landmarks_info.get('is_closed_eye', False)
        is_yawn = landmarks_info.get('is_yawn', False)
        
        self._ear_history.append(ear)
        self._mar_history.append(mar)
        
        if is_closed_eye:
            if self._closed_eye_start_time is None:
                self._closed_eye_start_time = time.time()
            self._blink_counter += 1
        else:
            if self._blink_counter >= self._config.eye_ar_consec_frames:
                self._total_blinks += 1
            self._blink_counter = 0
            self._closed_eye_start_time = None
        
        if is_yawn:
            if self._yawn_start_time is None:
                self._yawn_start_time = time.time()
        else:
            if self._yawn_start_time is not None:
                yawn_duration = time.time() - self._yawn_start_time
                if yawn_duration >= self._config.yawn_duration_threshold:
                    self._total_yawns += 1
                self._yawn_start_time = None
        
        self._calculate_status()
        return self._current_status
    
    def _calculate_status(self) -> None:
        if len(self._ear_history) < 10:
            self._current_status = FatigueStatus()
            return
        
        avg_ear = np.mean(self._ear_history)
        avg_mar = np.mean(self._mar_history)
        
        ear_score = max(0, (self._config.eye_ar_thresh - avg_ear) / self._config.eye_ar_thresh)
        mar_score = max(0, (avg_mar - self._config.mouth_ar_thresh) / self._config.mouth_ar_thresh) * 0.5
        
        blink_rate_score = min(1.0, self._total_blinks / 20.0) if self._total_blinks > 0 else 0
        yawn_score = min(1.0, self._total_yawns / 5.0) if self._total_yawns > 0 else 0
        
        score = (ear_score * 0.4 + mar_score * 0.2 + 
                blink_rate_score * 0.2 + yawn_score * 0.2)
        score = min(1.0, score)
        
        if score < 0.3:
            level = FatigueLevel.NORMAL
        elif score < 0.6:
            level = FatigueLevel.MILD
        else:
            level = FatigueLevel.SEVERE
        
        self._current_status = FatigueStatus(
            score=score,
            level=level,
            total_blinks=self._total_blinks,
            total_yawns=self._total_yawns,
            avg_ear=avg_ear,
            avg_mar=avg_mar,
            metadata={
                'ear_score': ear_score,
                'mar_score': mar_score,
                'blink_rate_score': blink_rate_score,
                'yawn_score': yawn_score
            }
        )
    
    def reset(self) -> None:
        self._blink_counter = 0
        self._total_blinks = 0
        self._closed_eye_start_time = None
        self._yawn_start_time = None
        self._total_yawns = 0
        self._ear_history.clear()
        self._mar_history.clear()
        self._current_status = FatigueStatus()
        self._logger.debug("Fatigue analyzer reset")
    
    def get_status(self) -> FatigueStatus:
        return self._current_status
    
    @property
    def intervention_threshold(self) -> float:
        return self._config.intervention_threshold


class GazeAnalyzerService(IGazeAnalyzer):
    def __init__(self, config: Optional[GazeConfig] = None):
        self._config = config or GazeConfig()
        self._logger = get_logger()
        
        self._gaze_away_start_time: Optional[float] = None
        self._total_gaze_away_count = 0
        self._total_gaze_away_duration = 0.0
        
        self._gaze_history: deque = deque(maxlen=60)
        
        self._current_status = GazeStatus()
        self._is_initialized = False
    
    def initialize(self, config: Dict[str, Any]) -> None:
        self._config = GazeConfig.from_dict(config)
        self.reset()
        self._is_initialized = True
        self._logger.info("Gaze analyzer initialized")
    
    def update(self, landmarks: Any, gaze_direction: str, 
               is_looking_away: bool) -> GazeStatus:
        self._gaze_history.append(gaze_direction)
        
        if is_looking_away:
            if self._gaze_away_start_time is None:
                self._gaze_away_start_time = time.time()
        else:
            if self._gaze_away_start_time is not None:
                gaze_away_duration = time.time() - self._gaze_away_start_time
                self._total_gaze_away_count += 1
                self._total_gaze_away_duration += gaze_away_duration
                self._gaze_away_start_time = None
        
        self._calculate_status(gaze_direction, is_looking_away)
        return self._current_status
    
    def _calculate_status(self, gaze_direction: str, is_looking_away: bool) -> None:
        if len(self._gaze_history) < 10:
            self._current_status = GazeStatus(
                direction=gaze_direction,
                is_looking_away=is_looking_away
            )
            return
        
        gaze_away_count = sum(1 for g in self._gaze_history if g != "center")
        gaze_away_ratio = gaze_away_count / len(self._gaze_history)
        
        current_gaze_away_duration = 0.0
        if self._gaze_away_start_time is not None:
            current_gaze_away_duration = time.time() - self._gaze_away_start_time
        
        duration_penalty = min(1.0, current_gaze_away_duration / self._config.distraction_threshold)
        
        score = (gaze_away_ratio * 0.6 + duration_penalty * 0.4)
        score = min(1.0, score)
        
        if score < 0.3:
            level = DistractionLevel.FOCUSED
        elif score < 0.6:
            level = DistractionLevel.SLIGHTLY_DISTRACTED
        else:
            level = DistractionLevel.DISTRACTED
        
        self._current_status = GazeStatus(
            score=score,
            level=level,
            direction=gaze_direction,
            is_looking_away=is_looking_away,
            total_gaze_away_count=self._total_gaze_away_count,
            total_gaze_away_duration=self._total_gaze_away_duration,
            metadata={
                'gaze_away_ratio': gaze_away_ratio,
                'duration_penalty': duration_penalty
            }
        )
    
    def reset(self) -> None:
        self._gaze_away_start_time = None
        self._total_gaze_away_count = 0
        self._total_gaze_away_duration = 0.0
        self._gaze_history.clear()
        self._current_status = GazeStatus()
        self._logger.debug("Gaze analyzer reset")
    
    def get_status(self) -> GazeStatus:
        return self._current_status
    
    @property
    def intervention_threshold(self) -> float:
        return self._config.intervention_threshold
