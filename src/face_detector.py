import numpy as np
import cv2
import dlib
from imutils import face_utils
from scipy.spatial import distance as dist
import os

class FaceDetector:
    def __init__(self, shape_predictor_path):
        self.detector = dlib.get_frontal_face_detector()
        self.predictor = dlib.shape_predictor(shape_predictor_path)
        self.EYE_AR_THRESH = 0.3
        self.EYE_AR_CONSEC_FRAMES = 3
        self.MOUTH_AR_THRESH = 0.5
        
        (self.lStart, self.lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
        (self.rStart, self.rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
        (self.mStart, self.mEnd) = face_utils.FACIAL_LANDMARKS_IDXS["mouth"]
        (self.nStart, self.nEnd) = face_utils.FACIAL_LANDMARKS_IDXS["nose"]
        
    def detect_face(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = self.detector(gray, 0)
        return gray, rects
    
    def get_landmarks(self, gray, rect):
        shape = self.predictor(gray, rect)
        shape = face_utils.shape_to_np(shape)
        return shape
    
    def eye_aspect_ratio(self, eye):
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def mouth_aspect_ratio(self, mouth):
        A = dist.euclidean(mouth[2], mouth[10])
        B = dist.euclidean(mouth[4], mouth[8])
        C = dist.euclidean(mouth[0], mouth[6])
        mar = (A + B) / (2.0 * C)
        return mar
    
    def analyze_eye_direction(self, eye_points, nose_point):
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
    
    def analyze_gaze(self, shape):
        leftEye = shape[self.lStart:self.lEnd]
        rightEye = shape[self.rStart:self.rEnd]
        nose_point = shape[33]
        
        left_eye_direction = self.analyze_eye_direction(leftEye, nose_point)
        right_eye_direction = self.analyze_eye_direction(rightEye, nose_point)
        
        if left_eye_direction == right_eye_direction:
            gaze_direction = left_eye_direction
        else:
            gaze_direction = "center"
        
        is_looking_away = gaze_direction != "center"
        
        return gaze_direction, is_looking_away
    
    def detect_fatigue(self, shape):
        leftEye = shape[self.lStart:self.lEnd]
        rightEye = shape[self.rStart:self.rEnd]
        mouth = shape[self.mStart:self.mEnd]
        
        leftEAR = self.eye_aspect_ratio(leftEye)
        rightEAR = self.eye_aspect_ratio(rightEye)
        ear = (leftEAR + rightEAR) / 2.0
        
        mar = self.mouth_aspect_ratio(mouth)
        
        is_closed_eye = ear < self.EYE_AR_THRESH
        is_yawn = mar > self.MOUTH_AR_THRESH
        
        return {
            'ear': ear,
            'mar': mar,
            'is_closed_eye': is_closed_eye,
            'is_yawn': is_yawn,
            'left_eye': leftEye,
            'right_eye': rightEye,
            'mouth': mouth
        }
    
    def draw_landmarks(self, frame, shape, fatigue_info, gaze_direction):
        leftEyeHull = cv2.convexHull(fatigue_info['left_eye'])
        rightEyeHull = cv2.convexHull(fatigue_info['right_eye'])
        mouthHull = cv2.convexHull(fatigue_info['mouth'])
        
        eye_color = (0, 255, 0)
        mouth_color = (0, 255, 0)
        
        if fatigue_info['is_closed_eye']:
            eye_color = (0, 0, 255)
        if fatigue_info['is_yawn']:
            mouth_color = (0, 0, 255)
        
        cv2.drawContours(frame, [leftEyeHull], -1, eye_color, 1)
        cv2.drawContours(frame, [rightEyeHull], -1, eye_color, 1)
        cv2.drawContours(frame, [mouthHull], -1, mouth_color, 1)
        
        for (x, y) in shape:
            cv2.circle(frame, (x, y), 1, (0, 255, 255), -1)
        
        cv2.putText(frame, f"Gaze: {gaze_direction}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"EAR: {fatigue_info['ear']:.2f}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"MAR: {fatigue_info['mar']:.2f}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return frame
