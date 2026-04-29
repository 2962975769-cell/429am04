import time
from collections import deque
import numpy as np

class FatigueAnalyzer:
    def __init__(self, eye_ar_thresh=0.3, eye_ar_consec_frames=3, 
                 mouth_ar_thresh=0.5, yawn_duration_threshold=2.0):
        self.EYE_AR_THRESH = eye_ar_thresh
        self.EYE_AR_CONSEC_FRAMES = eye_ar_consec_frames
        self.MOUTH_AR_THRESH = mouth_ar_thresh
        self.YAWN_DURATION_THRESHOLD = yawn_duration_threshold
        
        self.blink_counter = 0
        self.total_blinks = 0
        self.closed_eye_start_time = None
        self.yawn_start_time = None
        self.total_yawns = 0
        
        self.ear_history = deque(maxlen=60)
        self.mar_history = deque(maxlen=60)
        
        self.fatigue_score = 0.0
        self.fatigue_level = "normal"
        
    def update(self, fatigue_info):
        ear = fatigue_info['ear']
        mar = fatigue_info['mar']
        is_closed_eye = fatigue_info['is_closed_eye']
        is_yawn = fatigue_info['is_yawn']
        
        self.ear_history.append(ear)
        self.mar_history.append(mar)
        
        if is_closed_eye:
            if self.closed_eye_start_time is None:
                self.closed_eye_start_time = time.time()
            self.blink_counter += 1
        else:
            if self.blink_counter >= self.EYE_AR_CONSEC_FRAMES:
                self.total_blinks += 1
            self.blink_counter = 0
            self.closed_eye_start_time = None
        
        if is_yawn:
            if self.yawn_start_time is None:
                self.yawn_start_time = time.time()
        else:
            if self.yawn_start_time is not None:
                yawn_duration = time.time() - self.yawn_start_time
                if yawn_duration >= self.YAWN_DURATION_THRESHOLD:
                    self.total_yawns += 1
                self.yawn_start_time = None
        
        self._calculate_fatigue_score()
        
        return self._get_fatigue_status()
    
    def _calculate_fatigue_score(self):
        if len(self.ear_history) < 10:
            self.fatigue_score = 0.0
            self.fatigue_level = "normal"
            return
        
        avg_ear = np.mean(self.ear_history)
        avg_mar = np.mean(self.mar_history)
        
        ear_score = max(0, (self.EYE_AR_THRESH - avg_ear) / self.EYE_AR_THRESH)
        mar_score = max(0, (avg_mar - self.MOUTH_AR_THRESH) / self.MOUTH_AR_THRESH) * 0.5
        
        blink_rate_score = min(1.0, self.total_blinks / 20.0) if self.total_blinks > 0 else 0
        yawn_score = min(1.0, self.total_yawns / 5.0) if self.total_yawns > 0 else 0
        
        self.fatigue_score = (ear_score * 0.4 + mar_score * 0.2 + 
                              blink_rate_score * 0.2 + yawn_score * 0.2)
        self.fatigue_score = min(1.0, self.fatigue_score)
        
        if self.fatigue_score < 0.3:
            self.fatigue_level = "normal"
        elif self.fatigue_score < 0.6:
            self.fatigue_level = "mild"
        else:
            self.fatigue_level = "severe"
    
    def _get_fatigue_status(self):
        return {
            'fatigue_score': self.fatigue_score,
            'fatigue_level': self.fatigue_level,
            'total_blinks': self.total_blinks,
            'total_yawns': self.total_yawns,
            'avg_ear': np.mean(self.ear_history) if self.ear_history else 0,
            'avg_mar': np.mean(self.mar_history) if self.mar_history else 0
        }
    
    def reset(self):
        self.blink_counter = 0
        self.total_blinks = 0
        self.closed_eye_start_time = None
        self.yawn_start_time = None
        self.total_yawns = 0
        self.ear_history.clear()
        self.mar_history.clear()
        self.fatigue_score = 0.0
        self.fatigue_level = "normal"


class GazeAnalyzer:
    def __init__(self, gaze_away_threshold=5.0, distraction_threshold=10.0):
        self.GAZE_AWAY_THRESHOLD = gaze_away_threshold
        self.DISTRACTION_THRESHOLD = distraction_threshold
        
        self.gaze_away_start_time = None
        self.total_gaze_away_count = 0
        self.total_gaze_away_duration = 0.0
        
        self.gaze_history = deque(maxlen=60)
        self.distraction_score = 0.0
        self.distraction_level = "focused"
        
    def update(self, gaze_direction, is_looking_away):
        self.gaze_history.append(gaze_direction)
        
        if is_looking_away:
            if self.gaze_away_start_time is None:
                self.gaze_away_start_time = time.time()
        else:
            if self.gaze_away_start_time is not None:
                gaze_away_duration = time.time() - self.gaze_away_start_time
                self.total_gaze_away_count += 1
                self.total_gaze_away_duration += gaze_away_duration
                self.gaze_away_start_time = None
        
        self._calculate_distraction_score()
        
        return self._get_distraction_status()
    
    def _calculate_distraction_score(self):
        if len(self.gaze_history) < 10:
            self.distraction_score = 0.0
            self.distraction_level = "focused"
            return
        
        gaze_away_count = sum(1 for g in self.gaze_history if g != "center")
        gaze_away_ratio = gaze_away_count / len(self.gaze_history)
        
        current_gaze_away_duration = 0.0
        if self.gaze_away_start_time is not None:
            current_gaze_away_duration = time.time() - self.gaze_away_start_time
        
        duration_penalty = min(1.0, current_gaze_away_duration / self.DISTRACTION_THRESHOLD)
        
        self.distraction_score = (gaze_away_ratio * 0.6 + duration_penalty * 0.4)
        self.distraction_score = min(1.0, self.distraction_score)
        
        if self.distraction_score < 0.3:
            self.distraction_level = "focused"
        elif self.distraction_score < 0.6:
            self.distraction_level = "slightly_distracted"
        else:
            self.distraction_level = "distracted"
    
    def _get_distraction_status(self):
        return {
            'distraction_score': self.distraction_score,
            'distraction_level': self.distraction_level,
            'total_gaze_away_count': self.total_gaze_away_count,
            'total_gaze_away_duration': self.total_gaze_away_duration,
            'gaze_away_ratio': sum(1 for g in self.gaze_history if g != "center") / len(self.gaze_history) if self.gaze_history else 0
        }
    
    def reset(self):
        self.gaze_away_start_time = None
        self.total_gaze_away_count = 0
        self.total_gaze_away_duration = 0.0
        self.gaze_history.clear()
        self.distraction_score = 0.0
        self.distraction_level = "focused"
