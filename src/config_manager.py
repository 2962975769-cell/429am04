import configparser
import os

class ConfigManager:
    def __init__(self, config_path=None):
        if config_path is None:
            config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.ini')
        self.config_path = config_path
        self.config = configparser.ConfigParser()
        self.load_config()
    
    def load_config(self):
        if os.path.exists(self.config_path):
            self.config.read(self.config_path)
        else:
            self.create_default_config()
    
    def create_default_config(self):
        self.config['DEFAULT'] = {
            'camera_index': '0',
            'camera_width': '640',
            'camera_height': '480',
            'shape_predictor_path': 'models/shape_predictor_68_face_landmarks.dat',
            'eye_ar_thresh': '0.3',
            'eye_ar_consec_frames': '3',
            'mouth_ar_thresh': '0.5',
            'yawn_duration_threshold': '2.0',
            'distraction_threshold': '10.0',
            'gaze_away_threshold': '5.0',
            'work_apps': 'code, editor, ide, terminal, shell, cmd, powershell, excel, word, powerpoint, outlook',
            'entertainment_apps': 'game, steam, video, movie, music, spotify, netflix, youtube',
            'social_apps': 'wechat, qq, whatsapp, telegram, discord, slack',
            'intervention_mode': 'both',
            'light_color_temp': '6500',
            'light_color_temp_low': '3000',
            'light_color_temp_high': '8000',
            'sound_volume': '0.3',
            'sound_type': 'rain',
            'data_log_path': 'data/focus_log.csv',
            'heatmap_path': 'data/focus_heatmap.png',
            'log_interval': '10'
        }
        self.save_config()
    
    def save_config(self):
        os.makedirs(os.path.dirname(self.config_path), exist_ok=True)
        with open(self.config_path, 'w') as configfile:
            self.config.write(configfile)
    
    def get(self, key, fallback=None):
        return self.config.get('DEFAULT', key, fallback=fallback)
    
    def getint(self, key, fallback=0):
        return self.config.getint('DEFAULT', key, fallback=fallback)
    
    def getfloat(self, key, fallback=0.0):
        return self.config.getfloat('DEFAULT', key, fallback=fallback)
    
    def getlist(self, key, fallback=None):
        if fallback is None:
            fallback = []
        value = self.get(key, fallback='')
        if value:
            return [item.strip() for item in value.split(',')]
        return fallback
    
    def set(self, key, value):
        self.config['DEFAULT'][key] = str(value)
        self.save_config()
