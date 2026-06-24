#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Offline weight conversion: core types, configuration schemas, and protocols.

This package defines the stable contracts used by ``app/convert`` and
``processor/convert``. Implementations are added incrementally; callers
should depend on these interfaces rather than concrete orchestration code.
"""

from msmodelslim.core.convert.catalog import (
    DependencyMap,
    PreprocessResult,
    RestoreRule,
    TensorCatalog,
    TensorEntry,
)
from msmodelslim.core.convert.config import (
    ConvertConfig,
    ConvertDefaults,
    ConvertRule,
    ModuleRule,
    ParallelConfig,
    WeightMappingRule,
    WeightOpConfig,
)
from msmodelslim.core.convert.protocol import (
    ConvertContext,
    ICheckpointReader,
    IConvertExecutor,
    IIRTransformProcessor,
    IPreprocessExecutor,
    IRTaskBuilder,
    ISaveProcessorAdapter,
    IVirtualModelTreeBuilder,
)
from msmodelslim.core.convert.edges import RouteConstraints, TransformEdge
from msmodelslim.core.convert.extend import (
    CheckpointFormatDetector,
    ConvertExtensionRegistry,
    ModuleTensorProbe,
    SourceIRBinding,
    detect_checkpoint_profile,
    get_convert_extension_registry,
    register_auto_route,
    register_checkpoint_detector,
    register_convert_capability,
    register_module_probe,
    register_quant_mode,
    register_source_ir_binding,
    resolve_auto_route,
    resolve_quant_mode,
)
from msmodelslim.core.convert.quant_mode import CheckpointProfile, QuantMode
from msmodelslim.core.convert.router import IRRouter
from msmodelslim.core.convert.tasks import IRResult, IRTask, RoutedTask
from msmodelslim.core.convert.types import (
    IRKind,
    LossLevel,
    SourceIR,
    TensorRef,
    TensorRole,
)

__all__ = [
    "ConvertConfig",
    "ConvertDefaults",
    "ConvertRule",
    "ModuleRule",
    "ParallelConfig",
    "WeightMappingRule",
    "WeightOpConfig",
    "DependencyMap",
    "PreprocessResult",
    "RestoreRule",
    "TensorCatalog",
    "TensorEntry",
    "ConvertContext",
    "ICheckpointReader",
    "IConvertExecutor",
    "IIRTransformProcessor",
    "IPreprocessExecutor",
    "IRTaskBuilder",
    "ISaveProcessorAdapter",
    "IVirtualModelTreeBuilder",
    "RouteConstraints",
    "CheckpointFormatDetector",
    "CheckpointProfile",
    "ConvertExtensionRegistry",
    "ModuleTensorProbe",
    "QuantMode",
    "SourceIRBinding",
    "detect_checkpoint_profile",
    "get_convert_extension_registry",
    "register_auto_route",
    "register_checkpoint_detector",
    "register_convert_capability",
    "register_module_probe",
    "register_quant_mode",
    "register_source_ir_binding",
    "resolve_auto_route",
    "resolve_quant_mode",
    "IRRouter",
    "TransformEdge",
    "IRResult",
    "IRTask",
    "RoutedTask",
    "IRKind",
    "LossLevel",
    "SourceIR",
    "TensorRef",
    "TensorRole",
]
