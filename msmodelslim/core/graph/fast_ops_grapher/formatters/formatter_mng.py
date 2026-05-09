"""格式化器管理器，用于注册和管理不同的计算图格式化器。"""
from typing import Callable, Dict, TYPE_CHECKING

if TYPE_CHECKING:
    from msmodelslim.core.graph.fast_ops_grapher.exec_observer.exec_dag import ComputationGraph

_formatters: Dict[str, Callable[['ComputationGraph'], str]] = {}


def register_formatter(format_preset: str) -> Callable:
    def decorator(func: Callable[['ComputationGraph'], str]) -> Callable[['ComputationGraph'], str]:
        _formatters[format_preset] = func
        return func
    return decorator


def format_graph(format_preset: str, graph: 'ComputationGraph') -> str:
    if format_preset not in _formatters:
        raise KeyError(f"Formatter '{format_preset}' not found. Available formatters: {list(_formatters.keys())}")
    return _formatters[format_preset](graph)


def list_formatters() -> list[str]:
    return list(_formatters.keys())
