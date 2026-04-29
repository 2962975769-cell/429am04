import logging
import sys
import os
from typing import Optional, Dict, Any
from datetime import datetime
from enum import Enum


class ErrorCode(Enum):
    CONFIG_ERROR = "E001"
    INITIALIZATION_ERROR = "E002"
    CAMERA_ERROR = "E003"
    FACE_DETECTION_ERROR = "E004"
    WINDOW_MONITOR_ERROR = "E005"
    INTERVENTION_ERROR = "E006"
    DATA_STORAGE_ERROR = "E007"
    RESOURCE_ERROR = "E008"
    UNKNOWN_ERROR = "E999"


class FocusCompanionBaseError(Exception):
    def __init__(self, message: str, error_code: ErrorCode = ErrorCode.UNKNOWN_ERROR,
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        self.message = message
        self.error_code = error_code
        self.original_error = original_error
        self.context = context or {}
        self.timestamp = datetime.now()
        
        super().__init__(self._format_message())
    
    def _format_message(self) -> str:
        parts = [f"[{self.error_code.value}] {self.message}"]
        if self.original_error:
            parts.append(f"\nCaused by: {type(self.original_error).__name__}: {str(self.original_error)}")
        if self.context:
            parts.append(f"\nContext: {self.context}")
        return "".join(parts)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'error_code': self.error_code.value,
            'message': self.message,
            'timestamp': self.timestamp.isoformat(),
            'context': self.context,
            'original_error_type': type(self.original_error).__name__ if self.original_error else None
        }


class ConfigError(FocusCompanionBaseError):
    def __init__(self, message: str, original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        super().__init__(message, ErrorCode.CONFIG_ERROR, original_error, context)


class InitializationError(FocusCompanionBaseError):
    def __init__(self, message: str, component: str = "unknown",
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        context = context or {}
        context['component'] = component
        super().__init__(message, ErrorCode.INITIALIZATION_ERROR, original_error, context)


class CameraError(FocusCompanionBaseError):
    def __init__(self, message: str, camera_index: int = 0,
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        context = context or {}
        context['camera_index'] = camera_index
        super().__init__(message, ErrorCode.CAMERA_ERROR, original_error, context)


class FaceDetectionError(FocusCompanionBaseError):
    def __init__(self, message: str, original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        super().__init__(message, ErrorCode.FACE_DETECTION_ERROR, original_error, context)


class WindowMonitorError(FocusCompanionBaseError):
    def __init__(self, message: str, original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        super().__init__(message, ErrorCode.WINDOW_MONITOR_ERROR, original_error, context)


class InterventionError(FocusCompanionBaseError):
    def __init__(self, message: str, intervention_type: str = "unknown",
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        context = context or {}
        context['intervention_type'] = intervention_type
        super().__init__(message, ErrorCode.INTERVENTION_ERROR, original_error, context)


class DataStorageError(FocusCompanionBaseError):
    def __init__(self, message: str, operation: str = "unknown",
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        context = context or {}
        context['operation'] = operation
        super().__init__(message, ErrorCode.DATA_STORAGE_ERROR, original_error, context)


class ResourceError(FocusCompanionBaseError):
    def __init__(self, message: str, resource: str = "unknown",
                 original_error: Optional[Exception] = None,
                 context: Optional[Dict[str, Any]] = None):
        context = context or {}
        context['resource'] = resource
        super().__init__(message, ErrorCode.RESOURCE_ERROR, original_error, context)


def setup_logging(log_level: str = "INFO", 
                  log_file: Optional[str] = None,
                  console_output: bool = True) -> logging.Logger:
    logger = logging.getLogger("focus_companion")
    logger.setLevel(getattr(logging, log_level.upper()))
    logger.handlers = []
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(module)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(getattr(logging, log_level.upper()))
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("focus_companion")


def safe_execute(func, *args, default_return=None, 
                  error_message: str = "Error executing function",
                  logger: Optional[logging.Logger] = None,
                  **kwargs):
    try:
        return func(*args, **kwargs)
    except FocusCompanionBaseError as e:
        if logger:
            logger.error(str(e))
        return default_return
    except Exception as e:
        wrapped = FocusCompanionBaseError(
            error_message, 
            ErrorCode.UNKNOWN_ERROR, 
            original_error=e
        )
        if logger:
            logger.error(str(wrapped))
        return default_return


class ErrorHandler:
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or get_logger()
        self.error_history: list = []
    
    def handle(self, error: Exception, context: Optional[Dict[str, Any]] = None,
               reraise: bool = False) -> Optional[FocusCompanionBaseError]:
        if isinstance(error, FocusCompanionBaseError):
            wrapped = error
        else:
            wrapped = FocusCompanionBaseError(
                str(error),
                ErrorCode.UNKNOWN_ERROR,
                original_error=error,
                context=context
            )
        
        self.logger.error(str(wrapped))
        self.error_history.append(wrapped.to_dict())
        
        if len(self.error_history) > 100:
            self.error_history = self.error_history[-50:]
        
        if reraise:
            raise wrapped
        
        return wrapped
    
    def get_error_history(self, limit: int = 10) -> list:
        return self.error_history[-limit:]
    
    def clear_history(self) -> None:
        self.error_history.clear()
