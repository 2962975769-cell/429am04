import os
import numpy as np
from typing import Any, Dict, Optional, Tuple

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import dlib
    from imutils import face_utils
    from scipy.spatial import distance as dist
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False

from ..core import (
    IFaceDetector,
    CameraError,
    FaceDetectionError,
    get_logger
)
from ..config import FaceDetectionConfig, CameraConfig


class DlibFaceDetector(IFaceDetector):
    def __init__(self, config: Optional[FaceDetectionConfig] = None):
        self._config = config or FaceDetectionConfig()
        self._logger = get_logger()
        self._detector = None
        self._predictor = None
        self._is_initialized = False
        
        self.EYE_AR_THRESH = self._config.eye_ar_thresh if hasattr(self._config, 'eye_ar_thresh') else 0.3
        self.MOUTH_AR_THRESH = self._config.mouth_ar_thresh if hasattr(self._config, 'mouth_ar_thresh') else 0.5
        
        self._lStart = self._lEnd = 0
        self._rStart = self._rEnd = 0
        self._mStart = self._mEnd = 0
        self._nStart = self._nEnd = 0
    
    def initialize(self, config: Optional[Dict[str, Any]] = None) -> bool:
        if config:
            self._config = FaceDetectionConfig.from_dict(config)
        
        if not DLIB_AVAILABLE:
            raise FaceDetectionError(
                "dlib or imutils not installed. Please install required packages."
            )
        
        try:
            self._detector = dlib.get_frontal_face_detector()
            
            predictor_path = self._config.shape_predictor_path
            if not os.path.isabs(predictor_path):
                base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
                predictor_path = os.path.join(base_dir, predictor_path)
            
            if not os.path.exists(predictor_path):
                raise FaceDetectionError(
                    f"Shape predictor model not found: {predictor_path}",
                    context={'model_path': predictor_path}
                )
            
            self._predictor = dlib.shape_predictor(predictor_path)
            
            (self._lStart, self._lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
            (self._rStart, self._rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
            (self._mStart, self._mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
            (self._nStart, self._nEnd) = face_utils.FACIAL_LANDMARKS_IDXS["nose"]
            
            self._is_initialized = True
            self._logger.info("Face detector initialized successfully")
            return True
            
        except Exception as e:
            if isinstance(e, FaceDetectionError):
                raise
            raise FaceDetectionError(
                "Failed to initialize face detector",
                original_error=e
            )
    
    def detect(self, frame) -> Dict[str, Any]:
        if not self._is_initialized:
            raise FaceDetectionError("Face detector not initialized")
        
        if frame is None:
            raise FaceDetectionError("Frame is None")
        
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rects = self._detector(gray, self._config.upsample_num_times)
            
            return {
                'gray': gray,
                'rects': rects,
                'face_count': len(rects)
            }
        except Exception as e:
            raise FaceDetectionError(
                "Failed to detect faces",
                original_error=e
            )
    
    def get_landmarks(self, frame, detection) -> Any:
        if not self._is_initialized:
            raise FaceDetectionError("Face detector not initialized")
        
        try:
            gray = detection.get('gray')
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            rects = detection.get('rects', [])
            if not rects:
                return None
            
            rect = rects[0]
            shape = self._predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)
            
            return shape
        except Exception as e:
            raise FaceDetectionError(
                "Failed to get landmarks",
                original_error=e
            )
    
    def analyze_landmarks(self, shape: Any) -> Dict[str, Any]:
        if shape is None:
            return {}
        
        leftEye = shape[self._lStart:self._lEnd]
        rightEye = shape[self._rStart:self._rEnd]
        mouth = shape[self._mStart:self._mEnd]
        nose_point = shape[33]
        
        leftEAR = self._eye_aspect_ratio(leftEye)
        rightEAR = self._eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        
        mar = self._mouth_aspect_ratio(mouth)
        
        left_eye_direction = self._analyze_eye_direction(leftEye, nose_point)
        right_eye_direction = self._analyze_eye_direction(rightEye, nose_point)
        
        if left_eye_direction == right_eye_direction:
            gaze_direction = left_eye_direction
        else:
            gaze_direction = "center"
        
        is_closed_eye = ear < self.EYE_AR_THRESH
        is_yawn = mar > self.MOUTH_AR_THRESH
        is_looking_away = gaze_direction != "center"
        
        return {
            'ear': ear,
            'mar': mar,
            'is_closed_eye': is_closed_eye,
            'is_yawn': is_yawn,
            'gaze_direction': gaze_direction,
            'is_looking_away': is_looking_away,
            'left_eye': leftEye,
            'right_eye': rightEye,
            'mouth': mouth,
            'nose_point': nose_point
        }
    
    def _eye_aspect_ratio(self, eye) -> float:
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def _mouth_aspect_ratio(self, mouth) -> float:
        A = dist.euclidean(mouth[2], mouth[10])
        B = dist.euclidean(mouth[4], mouth[8])
        C = dist.euclidean(mouth[0], mouth[6])
        mar = (A + B) / (2.0 * C)
        return mar
    
    def _analyze_eye_direction(self, eye_points, nose_point) -> str:
        eye_center = np.mean(eye_points, axis=0)
        nose_x = nose_point[0]
        eye_x = eye_center[0]
        
        eye_width = np.max(eye_points[:, 0]) - np.min(eye_points[:, 0])
        
        if eye_width == 0:
            return "center"
        
        relative_x = (eye_x - nose_x) / eye_width
        
        if relative_x < -0.15:
            return "left"
        elif relative_x > 0.15:
            return "right"
        else:
            return "center"
    
    def draw_landmarks_on_frame(self, frame, shape: Any, analysis: Dict[str, Any]) -> Any:
        if shape is None or not analysis:
            return frame
        
        try:
            leftEyeHull = cv2.convexHull(analysis['left_eye'])
            rightEyeHull = cv2.convexHull(analysis['right_eye'])
            mouthHull = cv2.convexHull(analysis['mouth'])
            
            eye_color = (0, 255, 0)
            mouth_color = (0, 255, 0)
            
            if analysis['is_closed_eye']:
                eye_color = (0, 0, 255)
            if analysis['is_yawn']:
                mouth_color = (0, 0, 255)
            
            cv2.drawContours(frame, [leftEyeHull], -1, eye_color, 1)
            cv2.drawContours(frame, [rightEyeHull], -1, eye_color, 1)
            cv2.drawContours(frame, [mouthHull], -1, mouth_color, 1)
            
            for (x, y) in shape:
                cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)
            
            cv2.putText(frame, f"Gaze: {analysis['gaze_direction']}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"EAR: {analysis['ear']:.2f}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"MAR: {analysis['mar']:.2f}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            return frame
        except Exception as e:
            self._logger.warning(f"Failed to draw landmarks: {e}")
            return frame
    
    def release(self) -> None:
        self._detector = None
        self._predictor = None
        self._is_initialized = False
        self._logger.info("Face detector released")
    
    @property
    def is_initialized(self) -> bool:
        return self._is_initialized


class CameraManager:
    def __init__(self, config: Optional[CameraConfig] = None):
        self._config = config or CameraConfig()
        self._logger = get_logger()
        self._cap = None
        self._is_running = False
    
    def start(self) -> bool:
        if not CV2_AVAILABLE:
            raise CameraError(
                "OpenCV not installed. Please install opencv-python."
            )
        
        try:
            self._cap = cv2.VideoCapture(self._config.index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._config.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._config.height)
            self._cap.set(cv2.CAP_PROP_FPS, self._config.fps)
            
            if not self._cap.isOpened():
                raise CameraError(
                    f"Failed to open camera at index {self._config.index}",
                    camera_index=self._config.index
                )
            
            self._is_running = True
            self._logger.info(f"Camera started at index {self._config.index}")
            return True
            
        except Exception as e:
            if isinstance(e, CameraError):
                raise
            raise CameraError(
                "Failed to start camera",
                camera_index=self._config.index,
                original_error=e
            )
    
    def read_frame(self) -> Optional[Any]:
        if not self._is_running or self._cap is None:
            return None
        
        try:
            ret, frame = self._cap.read()
            if not ret:
                return None
            
            if self._config.flip:
                frame = cv2.flip(frame, 1)
            
            return frame
        except Exception as e:
            self._logger.warning(f"Failed to read frame: {e}")
            return None
    
    def stop(self) -> None:
        if self._cap:
            self._cap.release()
            self._cap = None
        self._is_running = False
        self._logger.info("Camera stopped")
    
    @property
    def is_running(self) -> bool:
        return self._is_running
    
    @property
    def config(self) -> CameraConfig:
        return self._config
