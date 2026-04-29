import threading
import time
from typing import Any, Dict, List, Optional, Callable
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from ..core import (
    IIntervention,
    IInterventionManager,
    IObservable,
    IObserver,
    InterventionType,
    EventPriority,
    get_event_bus,
    get_logger,
    InterventionError
)
from ..config import LightConfig, SoundConfig, InterventionConfig


class LightIntervention(IIntervention):
    def __init__(self, config: Optional[LightConfig] = None):
        self._config = config or LightConfig()
        self._logger = get_logger()
        
        self._current_temp = self._config.default_temp
        self._target_temp = self._config.default_temp
        self._is_active = False
        self._is_transitioning = False
        self._transition_thread: Optional[threading.Thread] = None
        
        self._on_change_callbacks: List[Callable[[int, tuple], None]] = []
    
    @property
    def name(self) -> str:
        return "light"
    
    @property
    def is_active(self) -> bool:
        return self._is_active
    
    def _kelvin_to_rgb(self, kelvin: int) -> tuple:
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
    
    def _transition_loop(self, start_temp: int, target_temp: int) -> None:
        start_time = time.time()
        
        while time.time() - start_time < self._config.transition_duration:
            progress = (time.time() - start_time) / self._config.transition_duration
            progress = min(1.0, max(0.0, progress))
            
            eased_progress = 1 - (1 - progress) ** 3
            
            self._current_temp = int(start_temp + (target_temp - start_temp) * eased_progress)
            self._notify_callbacks()
            
            time.sleep(0.05)
        
        self._current_temp = target_temp
        self._notify_callbacks()
        self._is_transitioning = False
    
    def _notify_callbacks(self) -> None:
        rgb = self._kelvin_to_rgb(self._current_temp)
        for callback in self._on_change_callbacks:
            try:
                callback(self._current_temp, rgb)
            except Exception as e:
                self._logger.warning(f"Light callback error: {e}")
    
    def start(self, intervention_type: InterventionType, **kwargs) -> None:
        if self._is_active:
            return
        
        self._is_active = True
        
        if intervention_type == InterventionType.FATIGUE:
            target_temp = self._config.warm_temp
        elif intervention_type == InterventionType.DISTRACTION:
            target_temp = self._config.cool_temp
        else:
            target_temp = self._config.default_temp
        
        self._set_temperature(target_temp, transition=True)
        self._logger.info(f"Light intervention started: {intervention_type.value}")
    
    def stop(self) -> None:
        if not self._is_active:
            return
        
        self._is_active = False
        self._set_temperature(self._config.default_temp, transition=True)
        self._logger.info("Light intervention stopped")
    
    def _set_temperature(self, temp: int, transition: bool = True) -> None:
        temp = max(self._config.min_temp, min(self._config.max_temp, temp))
        self._target_temp = temp
        
        if not transition:
            self._current_temp = temp
            self._notify_callbacks()
            return
        
        if self._is_transitioning:
            return
        
        self._is_transitioning = True
        self._transition_thread = threading.Thread(
            target=self._transition_loop,
            args=(self._current_temp, temp),
            daemon=True
        )
        self._transition_thread.start()
    
    def get_status(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'is_active': self._is_active,
            'current_temp': self._current_temp,
            'target_temp': self._target_temp,
            'is_transitioning': self._is_transitioning,
            'current_rgb': self._kelvin_to_rgb(self._current_temp)
        }
    
    def update_config(self, config: Dict[str, Any]) -> None:
        self._config = LightConfig.from_dict(config)
    
    def add_callback(self, callback: Callable[[int, tuple], None]) -> None:
        self._on_change_callbacks.append(callback)
    
    def remove_callback(self, callback: Callable[[int, tuple], None]) -> None:
        if callback in self._on_change_callbacks:
            self._on_change_callbacks.remove(callback)
    
    @property
    def current_rgb(self) -> tuple:
        return self._kelvin_to_rgb(self._current_temp)
    
    @property
    def current_temp(self) -> int:
        return self._current_temp


class SoundIntervention(IIntervention):
    def __init__(self, config: Optional[SoundConfig] = None):
        self._config = config or SoundConfig()
        self._logger = get_logger()
        
        self._is_playing = False
        self._current_sound_type = None
        self._play_thread: Optional[threading.Thread] = None
        
        self._audio_available = False
        self._soundfile = None
        self._sounddevice = None
        self._pyaudio = None
        
        self._setup_audio()
        
        self._sound_generators = {
            'rain': self._generate_rain_noise,
            'ocean': self._generate_ocean_noise,
            'wind': self._generate_wind_noise,
            'white_noise': self._generate_white_noise
        }
    
    def _setup_audio(self) -> None:
        try:
            import soundfile
            import sounddevice
            self._soundfile = soundfile
            self._sounddevice = sounddevice
            self._audio_available = True
            self._logger.info("sounddevice audio library loaded")
        except ImportError:
            try:
                import pyaudio
                self._pyaudio = pyaudio
                self._audio_available = True
                self._logger.info("pyaudio library loaded")
            except ImportError:
                self._logger.warning("No audio library available. Sound disabled.")
                self._audio_available = False
    
    @property
    def name(self) -> str:
        return "sound"
    
    @property
    def is_active(self) -> bool:
        return self._is_playing
    
    def _generate_white_noise(self, duration: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
        samples = int(duration * sample_rate)
        noise = np.random.randn(samples) * 0.5
        return noise.astype(np.float32)
    
    def _generate_rain_noise(self, duration: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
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
    
    def _generate_ocean_noise(self, duration: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples, endpoint=False)
        
        noise = np.random.randn(samples) * 0.2
        
        wave_freq = 0.3
        waves = np.sin(2 * np.pi * wave_freq * t) * 0.3 + \
                np.sin(2 * np.pi * wave_freq * 2 * t + np.pi/4) * 0.15
        
        noise = (noise + waves) * 0.5
        return noise.astype(np.float32)
    
    def _generate_wind_noise(self, duration: float = 1.0, sample_rate: int = 44100) -> np.ndarray:
        samples = int(duration * sample_rate)
        t = np.linspace(0, duration, samples, endpoint=False)
        
        noise = np.random.randn(samples) * 0.25
        
        gust_freq = 0.5
        gusts = np.sin(2 * np.pi * gust_freq * t) * 0.2 + 0.5
        noise = noise * gusts
        
        return noise.astype(np.float32)
    
    def _play_with_sounddevice(self, sound_type: str) -> None:
        sample_rate = 44100
        chunk_duration = 1.0
        
        try:
            stream = self._sounddevice.OutputStream(
                samplerate=sample_rate, 
                channels=1, 
                dtype='float32'
            )
            stream.start()
            
            while self._is_playing and self._current_sound_type == sound_type:
                generator = self._sound_generators.get(sound_type, self._generate_white_noise)
                noise = generator(chunk_duration, sample_rate)
                noise = noise * self._config.volume
                stream.write(noise)
            
            stream.stop()
            stream.close()
        except Exception as e:
            self._logger.warning(f"SoundDevice playback error: {e}")
            if self._pyaudio:
                self._play_with_pyaudio(sound_type)
    
    def _play_with_pyaudio(self, sound_type: str) -> None:
        sample_rate = 44100
        chunk_duration = 1.0
        
        p = self._pyaudio.PyAudio()
        
        stream = p.open(
            format=self._pyaudio.paFloat32,
            channels=1,
            rate=sample_rate,
            output=True
        )
        
        while self._is_playing and self._current_sound_type == sound_type:
            generator = self._sound_generators.get(sound_type, self._generate_white_noise)
            noise = generator(chunk_duration, sample_rate)
            noise = noise * self._config.volume
            stream.write(noise.tobytes())
        
        stream.stop_stream()
        stream.close()
        p.terminate()
    
    def start(self, intervention_type: InterventionType, **kwargs) -> None:
        if not self._audio_available:
            self._logger.warning("Audio not available. Cannot play sound.")
            return
        
        if self._is_playing:
            return
        
        self._is_playing = True
        
        if intervention_type == InterventionType.FATIGUE:
            sound_type = self._config.fatigue_sound
        elif intervention_type == InterventionType.DISTRACTION:
            sound_type = self._config.distraction_sound
        else:
            sound_type = self._config.default_sound
        
        self._current_sound_type = sound_type
        self._play_thread = threading.Thread(
            target=self._play_with_sounddevice,
            args=(sound_type,),
            daemon=True
        )
        self._play_thread.start()
        self._logger.info(f"Sound intervention started: {sound_type}")
    
    def stop(self) -> None:
        if not self._is_playing:
            return
        
        self._is_playing = False
        if self._play_thread:
            self._play_thread.join(timeout=2.0)
            self._play_thread = None
        self._logger.info("Sound intervention stopped")
    
    def get_status(self) -> Dict[str, Any]:
        return {
            'name': self.name,
            'is_active': self._is_playing,
            'current_sound': self._current_sound_type,
            'volume': self._config.volume,
            'audio_available': self._audio_available
        }
    
    def update_config(self, config: Dict[str, Any]) -> None:
        self._config = SoundConfig.from_dict(config)
    
    def set_volume(self, volume: float) -> None:
        self._config.volume = max(0.0, min(1.0, volume))


class InterventionManagerService(IInterventionManager):
    def __init__(self, config: Optional[InterventionConfig] = None):
        self._config = config or InterventionConfig()
        self._logger = get_logger()
        self._event_bus = get_event_bus()
        
        self._interventions: Dict[str, IIntervention] = {}
        self._active_interventions: List[str] = []
        self._intervention_type: Optional[InterventionType] = None
        
        self._last_intervention_time: Optional[float] = None
        self._observers: List[IObserver] = []
    
    def register_intervention(self, intervention: IIntervention) -> None:
        self._interventions[intervention.name] = intervention
        self._logger.info(f"Registered intervention: {intervention.name}")
    
    def unregister_intervention(self, name: str) -> bool:
        if name in self._interventions:
            intervention = self._interventions[name]
            if intervention.is_active:
                intervention.stop()
            del self._interventions[name]
            self._logger.info(f"Unregistered intervention: {name}")
            return True
        return False
    
    def get_intervention(self, name: str) -> Optional[IIntervention]:
        return self._interventions.get(name)
    
    def start_intervention(self, intervention_type: InterventionType,
                           intervention_names: Optional[List[str]] = None) -> None:
        if not self._config.enabled:
            return
        
        if self._intervention_type is not None:
            return
        
        if self._last_intervention_time:
            cooldown_remaining = time.time() - self._last_intervention_time
            if cooldown_remaining < self._config.cooldown_period:
                self._logger.debug(
                    f"Intervention cooldown active. Remaining: {self._config.cooldown_period - cooldown_remaining:.1f}s"
                )
                return
        
        target_interventions = intervention_names or list(self._interventions.keys())
        
        for name in target_interventions:
            if name in self._interventions:
                intervention = self._interventions[name]
                if not intervention.is_active:
                    intervention.start(intervention_type)
                    self._active_interventions.append(name)
        
        self._intervention_type = intervention_type
        self._last_intervention_time = time.time()
        
        self._event_bus.publish(
            'intervention_started',
            {'type': intervention_type.value, 'interventions': self._active_interventions}
        )
        
        self._logger.info(f"Intervention started: {intervention_type.value}")
    
    def stop_intervention(self) -> None:
        for name in self._active_interventions:
            if name in self._interventions:
                self._interventions[name].stop()
        
        self._active_interventions = []
        intervention_type = self._intervention_type
        self._intervention_type = None
        
        self._event_bus.publish(
            'intervention_stopped',
            {'previous_type': intervention_type.value if intervention_type else None}
        )
        
        self._logger.info("Intervention stopped")
    
    @property
    def is_intervention_active(self) -> bool:
        return self._intervention_type is not None
    
    def get_status(self) -> Dict[str, Any]:
        intervention_statuses = {
            name: intervention.get_status()
            for name, intervention in self._interventions.items()
        }
        
        return {
            'is_active': self.is_intervention_active,
            'intervention_type': self._intervention_type.value if self._intervention_type else None,
            'active_interventions': self._active_interventions,
            'interventions': intervention_statuses,
            'config': {
                'enabled': self._config.enabled,
                'mode': self._config.mode,
                'cooldown_period': self._config.cooldown_period
            }
        }
    
    def subscribe(self, observer: IObserver) -> None:
        self._observers.append(observer)
    
    def unsubscribe(self, observer: IObserver) -> None:
        if observer in self._observers:
            self._observers.remove(observer)
    
    def notify(self, event_type: str, data: Dict[str, Any]) -> None:
        for observer in self._observers:
            try:
                observer.update(event_type, data)
            except Exception as e:
                self._logger.warning(f"Observer notification error: {e}")
    
    def update_config(self, config: Dict[str, Any]) -> None:
        self._config = InterventionConfig.from_dict(config)
