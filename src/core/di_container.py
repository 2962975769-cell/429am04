import threading
from typing import Any, Dict, Type, Optional, Callable, List, Union
from abc import ABC, abstractmethod
from enum import Enum
import inspect
from dataclasses import dataclass, field
from datetime import datetime

from .exceptions import get_logger


class ServiceLifetime(Enum):
    SINGLETON = "singleton"
    TRANSIENT = "transient"
    SCOPED = "scoped"


@dataclass
class ServiceDescriptor:
    service_type: Type
    implementation_type: Optional[Type] = None
    instance: Optional[Any] = None
    factory: Optional[Callable] = None
    lifetime: ServiceLifetime = ServiceLifetime.SINGLETON
    tags: List[str] = field(default_factory=list)


class EventPriority(Enum):
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass(order=True)
class EventHandler:
    callback: Callable = field(compare=False)
    priority: EventPriority = EventPriority.NORMAL
    is_async: bool = False
    filter_func: Optional[Callable] = field(default=None, compare=False)
    
    def __post_init__(self):
        self._sort_key = (self.priority.value,)


class EventBus:
    def __init__(self):
        self._handlers: Dict[str, List[EventHandler]] = {}
        self._lock = threading.RLock()
        self._logger = get_logger()
    
    def subscribe(self, event_type: str, callback: Callable,
                  priority: EventPriority = EventPriority.NORMAL,
                  filter_func: Optional[Callable] = None) -> None:
        with self._lock:
            if event_type not in self._handlers:
                self._handlers[event_type] = []
            
            handler = EventHandler(
                callback=callback,
                priority=priority,
                filter_func=filter_func
            )
            self._handlers[event_type].append(handler)
            self._handlers[event_type].sort(reverse=True)
            
            self._logger.debug(f"Subscribed handler for event: {event_type}")
    
    def unsubscribe(self, event_type: str, callback: Callable) -> bool:
        with self._lock:
            if event_type not in self._handlers:
                return False
            
            handlers = self._handlers[event_type]
            for i, handler in enumerate(handlers):
                if handler.callback == callback:
                    handlers.pop(i)
                    self._logger.debug(f"Unsubscribed handler for event: {event_type}")
                    return True
            
            return False
    
    def publish(self, event_type: str, data: Optional[Dict[str, Any]] = None,
                synchronous: bool = True) -> None:
        data = data or {}
        
        with self._lock:
            handlers = self._handlers.get(event_type, []).copy()
        
        for handler in handlers:
            try:
                if handler.filter_func and not handler.filter_func(event_type, data):
                    continue
                
                if synchronous:
                    handler.callback(event_type, data)
                else:
                    thread = threading.Thread(
                        target=handler.callback,
                        args=(event_type, data),
                        daemon=True
                    )
                    thread.start()
                    
            except Exception as e:
                self._logger.error(
                    f"Error in event handler for {event_type}: {e}"
                )
    
    def clear(self, event_type: Optional[str] = None) -> None:
        with self._lock:
            if event_type:
                if event_type in self._handlers:
                    del self._handlers[event_type]
            else:
                self._handlers.clear()


class DependencyContainer:
    def __init__(self):
        self._services: Dict[Type, ServiceDescriptor] = {}
        self._named_services: Dict[str, ServiceDescriptor] = {}
        self._lock = threading.RLock()
        self._logger = get_logger()
        self._scoped_instances: Dict[str, Dict[Type, Any]] = {}
        self._current_scope: Optional[str] = None
    
    def register(self, service_type: Type, 
                 implementation_type: Optional[Type] = None,
                 instance: Optional[Any] = None,
                 factory: Optional[Callable] = None,
                 lifetime: ServiceLifetime = ServiceLifetime.SINGLETON,
                 tags: Optional[List[str]] = None) -> None:
        with self._lock:
            descriptor = ServiceDescriptor(
                service_type=service_type,
                implementation_type=implementation_type,
                instance=instance,
                factory=factory,
                lifetime=lifetime,
                tags=tags or []
            )
            
            self._services[service_type] = descriptor
            self._logger.debug(f"Registered service: {service_type.__name__}")
    
    def register_named(self, name: str, 
                        service_type: Type,
                        implementation_type: Optional[Type] = None,
                        instance: Optional[Any] = None,
                        factory: Optional[Callable] = None,
                        lifetime: ServiceLifetime = ServiceLifetime.SINGLETON,
                        tags: Optional[List[str]] = None) -> None:
        with self._lock:
            descriptor = ServiceDescriptor(
                service_type=service_type,
                implementation_type=implementation_type,
                instance=instance,
                factory=factory,
                lifetime=lifetime,
                tags=tags or []
            )
            
            self._named_services[name] = descriptor
            self._logger.debug(f"Registered named service: {name} -> {service_type.__name__}")
    
    def resolve(self, service_type: Type) -> Any:
        with self._lock:
            if service_type not in self._services:
                raise ValueError(f"Service not registered: {service_type.__name__}")
            
            descriptor = self._services[service_type]
            return self._resolve_descriptor(descriptor)
    
    def resolve_named(self, name: str) -> Any:
        with self._lock:
            if name not in self._named_services:
                raise ValueError(f"Named service not registered: {name}")
            
            descriptor = self._named_services[name]
            return self._resolve_descriptor(descriptor)
    
    def _resolve_descriptor(self, descriptor: ServiceDescriptor) -> Any:
        if descriptor.lifetime == ServiceLifetime.SINGLETON:
            if descriptor.instance is not None:
                return descriptor.instance
            
            instance = self._create_instance(descriptor)
            descriptor.instance = instance
            return instance
        
        elif descriptor.lifetime == ServiceLifetime.SCOPED:
            if self._current_scope is None:
                raise ValueError("No active scope for scoped service")
            
            scope_instances = self._scoped_instances.setdefault(self._current_scope, {})
            if descriptor.service_type in scope_instances:
                return scope_instances[descriptor.service_type]
            
            instance = self._create_instance(descriptor)
            scope_instances[descriptor.service_type] = instance
            return instance
        
        else:
            return self._create_instance(descriptor)
    
    def _create_instance(self, descriptor: ServiceDescriptor) -> Any:
        if descriptor.factory is not None:
            return descriptor.factory(self)
        
        implementation_type = descriptor.implementation_type or descriptor.service_type
        
        if inspect.isclass(implementation_type):
            signature = inspect.signature(implementation_type.__init__)
            params = {}
            
            for param_name, param in signature.parameters.items():
                if param_name == 'self':
                    continue
                
                if param.annotation != inspect.Parameter.empty:
                    if param.annotation in self._services:
                        params[param_name] = self.resolve(param.annotation)
                
                if param.default == inspect.Parameter.empty and param_name not in params:
                    if param_name in self._named_services:
                        params[param_name] = self.resolve_named(param_name)
            
            return implementation_type(**params)
        
        return implementation_type
    
    def begin_scope(self, scope_id: Optional[str] = None) -> str:
        if scope_id is None:
            scope_id = f"scope_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        
        self._current_scope = scope_id
        self._logger.debug(f"Begin scope: {scope_id}")
        return scope_id
    
    def end_scope(self, scope_id: str) -> None:
        with self._lock:
            if scope_id in self._scoped_instances:
                for instance in self._scoped_instances[scope_id].values():
                    if hasattr(instance, '__enter__') and hasattr(instance, '__exit__'):
                        if hasattr(instance, 'close'):
                            try:
                                instance.close()
                            except Exception as e:
                                self._logger.error(f"Error closing scoped instance: {e}")
                
                del self._scoped_instances[scope_id]
            
            if self._current_scope == scope_id:
                self._current_scope = None
        
        self._logger.debug(f"End scope: {scope_id}")
    
    def resolve_all_by_tag(self, tag: str) -> List[Any]:
        instances = []
        
        for descriptor in self._services.values():
            if tag in descriptor.tags:
                instances.append(self._resolve_descriptor(descriptor))
        
        for descriptor in self._named_services.values():
            if tag in descriptor.tags:
                instances.append(self._resolve_descriptor(descriptor))
        
        return instances
    
    def is_registered(self, service_type: Type) -> bool:
        return service_type in self._services
    
    def is_registered_named(self, name: str) -> bool:
        return name in self._named_services
    
    def clear(self) -> None:
        with self._lock:
            for descriptor in self._services.values():
                if descriptor.instance is not None:
                    if hasattr(descriptor.instance, 'stop'):
                        try:
                            descriptor.instance.stop()
                        except Exception as e:
                            self._logger.error(f"Error stopping service instance: {e}")
            
            self._services.clear()
            self._named_services.clear()
            self._scoped_instances.clear()
            self._current_scope = None


class Module(ABC):
    @abstractmethod
    def configure(self, container: DependencyContainer) -> None:
        pass


class ModuleLoader:
    def __init__(self, container: DependencyContainer):
        self._container = container
        self._modules: List[Module] = []
        self._logger = get_logger()
    
    def load_module(self, module: Module) -> None:
        module.configure(self._container)
        self._modules.append(module)
        self._logger.info(f"Loaded module: {module.__class__.__name__}")
    
    def load_modules(self, modules: List[Module]) -> None:
        for module in modules:
            self.load_module(module)


_global_container: Optional[DependencyContainer] = None
_global_event_bus: Optional[EventBus] = None


def get_container() -> DependencyContainer:
    global _global_container
    if _global_container is None:
        _global_container = DependencyContainer()
    return _global_container


def get_event_bus() -> EventBus:
    global _global_event_bus
    if _global_event_bus is None:
        _global_event_bus = EventBus()
    return _global_event_bus


def set_container(container: DependencyContainer) -> None:
    global _global_container
    _global_container = container


def set_event_bus(event_bus: EventBus) -> None:
    global _global_event_bus
    _global_event_bus = event_bus
