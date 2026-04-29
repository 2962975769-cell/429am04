import numpy as np
import threading
import time
import os

class LightTemperatureController:
    def __init__(self, default_temp=6500, min_temp=2700, max_temp=10000):
        self.default_temp = default_temp
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.current_temp = default_temp
        self.target_temp = default_temp
        self.is_running = False
        self.transition_thread = None
        self.transition_duration = 3.0
        
        self.on_color_callbacks = []
    
    def kelvin_to_rgb(self, kelvin):
        temp = kelvin / 100.0
        
        if temp <= 66:
            red = 255
            green = temp
            green = 99.4708025861 * np.log(green) - 161.1195681661
            
            if temp <= 19:
                blue = 0
            else:
                blue = temp - 10
                blue = 138.5177312231 * np.log(blue) - 305.0447927307
        else:
            red = temp - 60
            red = 329.698727446 * np.power(red, -0.1332047592)
            
            green = temp - 60
            green = 288.1221695283 * np.power(green, -0.0755148492)
            
            blue = 255
        
        red = max(0, min(255, red))
        green = max(0, min(255, green))
        blue = max(0, min(255, blue))
        
        return int(red), int(green), int(blue)
    
    def set_temperature(self, temp, transition=True):
        temp = max(self.min_temp, min(self.max_temp, temp))
        self.target_temp = temp
        
        if not transition:
            self.current_temp = temp
            self._notify_callbacks()
            return
        
        self._start_transition()
    
    def _start_transition(self):
        if self.is_running:
            return
        
        self.is_running = True
        self.transition_thread = threading.Thread(target=self._transition_loop, daemon=True)
        self.transition_thread.start()
    
    def _transition_loop(self):
        start_temp = self.current_temp
        target_temp = self.target_temp
        start_time = time.time()
        
        while time.time() - start_time < self.transition_duration:
            progress = (time.time() - start_time) / self.transition_duration
            progress = min(1.0, max(0.0, progress))
            
            eased_progress = 1 - (1 - progress) ** 3
            
            self.current_temp = start_temp + (target_temp - start_temp) * eased_progress
            self._notify_callbacks()
            
            time.sleep(0.05)
        
        self.current_temp = target_temp
        self._notify_callbacks()
        self.is_running = False
    
    def set_warm(self):
        self.set_temperature(3000)
    
    def set_cool(self):
        self.set_temperature(8000)
    
    def set_default(self):
        self.set_temperature(self.default_temp)
    
    def add_callback(self, callback):
        self.on_color_callbacks.append(callback)
    
    def remove_callback(self, callback):
        if callback in self.on_color_callbacks:
            self.on_color_callbacks.remove(callback)
    
    def _notify_callbacks(self):
        rgb = self.kelvin_to_rgb(self.current_temp)
        for callback in self.on_color_callbacks:
            try:
                callback(self.current_temp, rgb)
            except Exception as e:
                print(f"Callback error: {e}")
    
    def get_current_rgb(self):
        return self.kelvin_to_rgb(self.current_temp)
    
    def stop(self):
        self.is_running = False
        if self.transition_thread:
            self.transition_thread.join(timeout=1.0)


class WhiteNoisePlayer:
    def __init__(self, volume=0.3):
        self.volume = volume
        self.is_playing = False
        self.play_thread = None
        self.current_sound_type = None
        self.audio_available = False
        
        try:
            import soundfile
            import sounddevice
            self.soundfile = soundfile
            self.sounddevice = sounddevice
            self.audio_available = True
        except ImportError:
            try:
                import pyaudio
                self.pyaudio = pyaudio
                self.audio_available = True
            except ImportError:
                print("Warning: No audio library available. White noise playback disabled.")
                self.audio_available = False
        
        self.sound_types = {
            'rain': self._generate_rain_noise,
            'ocean': self._generate_ocean_noise,
            'wind': self._generate_wind_noise,
            'white_noise': self._generate_white_noise
        }
    
    def _generate_white_noise(self, duration=1.0, sample_rate=44100):
        samples = int(duration * sample_rate)
        noise = np.random.randn(samples) * 0.5
        return noise.astype(np.float32)
    
    def _generate_rain_noise(self, duration=1.0, sample_rate=44100):
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples, endpoint=False)
        
        noise1 = np.random.randn(samples) * 0.3
        
        drops = np.zeros(samples)
        drop_count = int(duration * 10)
        for _ in range(drop_count):
            start = np.random.randint(0, samples)
            drop_duration = int(sample_rate * 0.01)
            end = min(start + drop_duration, samples)
            drop = np.exp(-np.linspace(0, 3, end - start)) * 0.5
            drops[start:end] += drop
        
        noise = (noise1 + drops) * 0.5
        return noise.astype(np.float32)
    
    def _generate_ocean_noise(self, duration=1.0, sample_rate=44100):
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples, endpoint=False)
        
        noise = np.random.randn(samples) * 0.2
        
        wave_freq = 0.3
        waves = np.sin(2 * np.pi * wave_freq * t) * 0.3 + \
                np.sin(2 * np.pi * wave_freq * 2 * t + np.pi/4) * 0.15
        
        noise = (noise + waves) * 0.5
        return noise.astype(np.float32)
    
    def _generate_wind_noise(self, duration=1.0, sample_rate=44100):
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples, endpoint=False)
        
        noise = np.random.randn(samples) * 0.25
        
        gust_freq = 0.5
        gusts = np.sin(2 * np.pi * gust_freq * t) * 0.2 + 0.5
        noise = noise * gusts
        
        return noise.astype(np.float32)
    
    def _play_loop(self, sound_type):
        if not self.audio_available:
            return
        
        sample_rate = 44100
        chunk_duration = 1.0
        
        try:
            stream = self.sounddevice.OutputStream(samplerate=sample_rate, channels=1, dtype='float32')
            stream.start()
            
            while self.is_playing and self.current_sound_type == sound_type:
                noise = self.sound_types[sound_type](chunk_duration, sample_rate)
                noise = noise * self.volume
                stream.write(noise)
            
            stream.stop()
            stream.close()
        except Exception as e:
            print(f"Audio playback error: {e}")
            try:
                self._play_with_pyaudio(sound_type)
            except Exception as e2:
                print(f"PyAudio playback also failed: {e2}")
    
    def _play_with_pyaudio(self, sound_type):
        if not hasattr(self, 'pyaudio'):
            return
        
        sample_rate = 44100
        chunk_duration = 1.0
        
        p = self.pyaudio.PyAudio()
        
        stream = p.open(format=self.pyaudio.paFloat32,
                        channels=1,
                        rate=sample_rate,
                        output=True)
        
        while self.is_playing and self.current_sound_type == sound_type:
            noise = self.sound_types[sound_type](chunk_duration, sample_rate)
            noise = noise * self.volume
            stream.write(noise.tobytes())
        
        stream.stop_stream()
        stream.close()
        p.terminate()
    
    def play(self, sound_type='rain'):
        if not self.audio_available:
            print("Audio not available. Cannot play white noise.")
            return
        
        if self.is_playing:
            self.stop()
        
        self.is_playing = True
        self.current_sound_type = sound_type
        self.play_thread = threading.Thread(target=self._play_loop, args=(sound_type,), daemon=True)
        self.play_thread.start()
    
    def stop(self):
        self.is_playing = False
        if self.play_thread:
            self.play_thread.join(timeout=2.0)
            self.play_thread = None
    
    def set_volume(self, volume):
        self.volume = max(0.0, min(1.0, volume))
    
    def get_available_sounds(self):
        return list(self.sound_types.keys())


class InterventionManager:
    def __init__(self, mode='both', default_temp=6500, volume=0.3):
        self.mode = mode
        self.light_controller = LightTemperatureController(default_temp=default_temp)
        self.noise_player = WhiteNoisePlayer(volume=volume)
        
        self.intervention_active = False
        self.intervention_type = None
        
        self.on_intervention_start = []
        self.on_intervention_stop = []
    
    def start_intervention(self, intervention_type='fatigue'):
        if self.intervention_active:
            return
        
        self.intervention_active = True
        self.intervention_type = intervention_type
        
        if self.mode in ['light', 'both']:
            if intervention_type == 'fatigue':
                self.light_controller.set_warm()
            elif intervention_type == 'distraction':
                self.light_controller.set_cool()
        
        if self.mode in ['sound', 'both']:
            sound_type = 'rain' if intervention_type == 'fatigue' else 'ocean'
            self.noise_player.play(sound_type)
        
        self._notify_start(intervention_type)
    
    def stop_intervention(self):
        if not self.intervention_active:
            return
        
        self.intervention_active = False
        self.intervention_type = None
        
        if self.mode in ['light', 'both']:
            self.light_controller.set_default()
        
        if self.mode in ['sound', 'both']:
            self.noise_player.stop()
        
        self._notify_stop()
    
    def _notify_start(self, intervention_type):
        for callback in self.on_intervention_start:
            try:
                callback(intervention_type)
            except Exception as e:
                print(f"Callback error: {e}")
    
    def _notify_stop(self):
        for callback in self.on_intervention_stop:
            try:
                callback()
            except Exception as e:
                print(f"Callback error: {e}")
    
    def add_start_callback(self, callback):
        self.on_intervention_start.append(callback)
    
    def add_stop_callback(self, callback):
        self.on_intervention_stop.append(callback)
    
    def set_mode(self, mode):
        if mode not in ['light', 'sound', 'both']:
            raise ValueError("Mode must be 'light', 'sound', or 'both'")
        self.mode = mode
    
    def get_status(self):
        return {
            'intervention_active': self.intervention_active,
            'intervention_type': self.intervention_type,
            'mode': self.mode,
            'current_temp': self.light_controller.current_temp,
            'is_playing': self.noise_player.is_playing
        }
    
    def stop(self):
        self.stop_intervention()
        self.light_controller.stop()
        self.noise_player.stop()
