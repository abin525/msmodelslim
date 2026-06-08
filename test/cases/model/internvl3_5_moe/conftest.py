import sys
import types
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

_created_modules = {}
_original_modules = {}


def _mock_torchvision():
    if "torchvision" not in sys.modules:
        _original_modules["torchvision"] = None
        torchvision = types.ModuleType("torchvision")
        torchvision.__spec__ = types.ModuleType("torchvision_spec")
        torchvision.__spec__.name = "torchvision"
        torchvision.__spec__.origin = "mock"
        torchvision.__path__ = []

        torchvision.transforms = types.ModuleType("torchvision.transforms")
        torchvision.transforms.__spec__ = types.ModuleType("torchvision.transforms_spec")
        torchvision.transforms.__spec__.name = "torchvision.transforms"
        torchvision.transforms.__spec__.origin = "mock"
        torchvision.transforms.Compose = MagicMock
        torchvision.transforms.Resize = MagicMock
        torchvision.transforms.ToTensor = MagicMock
        torchvision.transforms.Normalize = MagicMock
        torchvision.transforms.CenterCrop = MagicMock
        torchvision.transforms.Lambda = MagicMock
        torchvision.transforms.RandomResizedCrop = MagicMock
        torchvision.transforms.InterpolationMode = SimpleNamespace(
            NEAREST=0, BILINEAR=1, BICUBIC=2, LANCZOS=3, BOX=4, HAMMING=5,
        )

        torchvision.io = types.ModuleType("torchvision.io")
        torchvision.io.__spec__ = types.ModuleType("torchvision.io_spec")
        torchvision.io.__spec__.name = "torchvision.io"
        torchvision.io.__spec__.origin = "mock"

        sys.modules["torchvision"] = torchvision
        sys.modules["torchvision.transforms"] = torchvision.transforms
        sys.modules["torchvision.io"] = torchvision.io
        _created_modules["torchvision"] = torchvision
        _created_modules["torchvision.transforms"] = torchvision.transforms
        _created_modules["torchvision.io"] = torchvision.io
    else:
        _original_modules["torchvision"] = sys.modules["torchvision"]
        if "torchvision.transforms" not in sys.modules:
            _original_modules["torchvision.transforms"] = None
        else:
            _original_modules["torchvision.transforms"] = sys.modules["torchvision.transforms"]
        if "torchvision.io" not in sys.modules:
            _original_modules["torchvision.io"] = None
        else:
            _original_modules["torchvision.io"] = sys.modules["torchvision.io"]


def _mock_torch_npu():
    if "torch_npu" not in sys.modules:
        _original_modules["torch_npu"] = None
        torch_npu_spec = types.ModuleType(name="torch_npu")
        mock_torch_npu = Mock(__spec__=torch_npu_spec)
        sys.modules["torch_npu"] = mock_torch_npu
        _created_modules["torch_npu"] = mock_torch_npu
    else:
        _original_modules["torch_npu"] = sys.modules["torch_npu"]

    import torch

    if not hasattr(torch, "npu") or isinstance(getattr(torch, "npu", None), Mock):
        mock_npu = Mock()
        mock_npu.is_available = Mock(return_value=False)
        mock_npu.current_device = Mock(return_value=0)
        mock_npu.get_device_name = Mock(return_value="Ascend910")
        torch.npu = mock_npu


def _make_modeling_qwen3_moe():
    m = types.ModuleType("transformers.models.qwen3_moe.modeling_qwen3_moe")

    class MockQwen3MoeDecoderLayer:
        pass

    m.Qwen3MoeDecoderLayer = MockQwen3MoeDecoderLayer
    return m


def _setup_mock_modules():
    _mock_torchvision()
    _mock_torch_npu()

    import transformers

    _original_modules["transformers"] = transformers

    if "transformers.masking_utils" not in sys.modules:
        _original_modules["transformers.masking_utils"] = None
        masking_utils = types.ModuleType("transformers.masking_utils")
        masking_utils.create_causal_mask = MagicMock()
        sys.modules["transformers.masking_utils"] = masking_utils
        _created_modules["transformers.masking_utils"] = masking_utils
    else:
        _original_modules["transformers.masking_utils"] = sys.modules["transformers.masking_utils"]
        masking_utils = sys.modules["transformers.masking_utils"]
        if not hasattr(masking_utils, "create_causal_mask"):
            masking_utils.create_causal_mask = MagicMock()

    setattr(transformers, "masking_utils", masking_utils)

    if "transformers.models" not in sys.modules:
        import transformers.models
    _original_modules["transformers.models"] = sys.modules["transformers.models"]
    models_module = sys.modules["transformers.models"]

    if "transformers.models.qwen3_moe" not in sys.modules:
        _original_modules["transformers.models.qwen3_moe"] = None
        qwen3_moe_module = types.ModuleType("transformers.models.qwen3_moe")
        sys.modules["transformers.models.qwen3_moe"] = qwen3_moe_module
        setattr(models_module, "qwen3_moe", qwen3_moe_module)
        _created_modules["transformers.models.qwen3_moe"] = qwen3_moe_module
    else:
        _original_modules["transformers.models.qwen3_moe"] = sys.modules["transformers.models.qwen3_moe"]
        qwen3_moe_module = sys.modules["transformers.models.qwen3_moe"]

    modeling_key = "transformers.models.qwen3_moe.modeling_qwen3_moe"
    if modeling_key not in sys.modules:
        _original_modules[modeling_key] = sys.modules.get(modeling_key)
        mock_modeling = _make_modeling_qwen3_moe()
        sys.modules[modeling_key] = mock_modeling
        setattr(qwen3_moe_module, "modeling_qwen3_moe", mock_modeling)
        _created_modules[modeling_key] = mock_modeling
    else:
        _original_modules[modeling_key] = sys.modules[modeling_key]
        mock_modeling = sys.modules[modeling_key]
        if not hasattr(mock_modeling, "Qwen3MoeDecoderLayer"):
            mock_modeling.Qwen3MoeDecoderLayer = type("MockQwen3MoeDecoderLayer", (), {})


def pytest_configure(config):
    _setup_mock_modules()


def pytest_unconfigure(config):
    for module_name in _created_modules:
        if module_name in sys.modules:
            del sys.modules[module_name]
        if _original_modules.get(module_name) is not None:
            sys.modules[module_name] = _original_modules[module_name]
