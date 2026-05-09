"""计算图格式化器模块。"""
from msmodelslim.core.graph.fast_ops_grapher.formatters.formatter_mng import register_formatter, format_graph, list_formatters
from msmodelslim.core.graph.fast_ops_grapher.formatters.dot_formatter import dot_formatter

__all__ = [
    "register_formatter",
    "format_graph",
    "list_formatters",
    "dot_formatter",
]
