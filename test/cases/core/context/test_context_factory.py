#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Tests for Context factory and context behavior.
"""

import pytest

from msmodelslim.core.context.base import LocalContextFactory, SharedContextFactory, Namespace
from msmodelslim.core.context.interface import ContextManager, get_current_context


def test_context_factory_single_process():
    factory = LocalContextFactory()
    ctx = factory.create()
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("Quarot")
        assert isinstance(ctx_obj["Quarot"].state, dict)
        assert isinstance(ctx_obj["Quarot"].debug, dict)
        ctx_obj["Quarot"].state["foo"] = "bar"
        ctx_obj["Quarot"].debug["baz"] = 1
        assert ctx_obj["Quarot"].state["foo"] == "bar"
        assert ctx_obj["Quarot"].debug["baz"] == 1


def _debug_write_worker(config, start_event, payload):
    ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        for key, value in payload.items():
            ctx_obj["quarot"].debug[key] = value
            # Note: Don't assert equality here for 'same_key' as it has race condition
            # Only validate for unique keys
            if key != "same_key":
                stored_value = ctx_obj["quarot"].debug[key]
                if hasattr(value, "dtype") and hasattr(value, "shape"):
                    import torch
                    assert torch.allclose(stored_value, value)
                else:
                    assert stored_value == value


def _debug_read_worker(config, start_event, expected_values, tensor_keys, same_values):
    ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        debug_namespace = ctx_obj["quarot"].debug
        for key, expected in expected_values.items():
            if key in tensor_keys:
                import torch
                assert torch.allclose(debug_namespace.get(key), expected)
            else:
                assert debug_namespace.get(key) == expected
        assert ctx_obj["quarot"].debug.get("same_key") in same_values


def _run_two_processes(config, target, args_a, args_b):
    mp = pytest.importorskip("torch.multiprocessing")
    ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp

    start_event = ctx.Event()
    p1 = ctx.Process(
        target=target,
        args=(config, start_event, *args_a),
    )
    p2 = ctx.Process(
        target=target,
        args=(config, start_event, *args_b),
    )
    p1.start()
    p2.start()
    start_event.set()
    p1.join(timeout=30)
    p2.join(timeout=30)

    assert p1.exitcode == 0
    assert p2.exitcode == 0


def test_context_factory_multi_process_full_context():
    torch = pytest.importorskip("torch")
    factory = SharedContextFactory()
    parent_ctx = factory.create()
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("quarot")
        config = ctx_obj.get_connection_info()
        tensor_a = torch.tensor([1, 2], device="cpu")
        tensor_b = torch.tensor([3, 4], device="cpu")
        _run_two_processes(
            config,
            _debug_write_worker,
            ({"same_key": "value_a", "key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a},),
            ({"same_key": "value_b", "key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b},),
        )
        _run_two_processes(
            config,
            _debug_read_worker,
            ({"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}, {"tensor_a"}, {"value_a", "value_b"}),
            ({"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}, {"tensor_b"}, {"value_a", "value_b"}),
        )
    
        assert ctx_obj["quarot"].debug["key_a"] == "value_a"
        assert ctx_obj["quarot"].debug["key_b"] == "value_b"
        assert ctx_obj["quarot"].debug["dict_a"] == {"k": "v"}
        assert ctx_obj["quarot"].debug["dict_b"] == {"x": 1}
        assert torch.allclose(ctx_obj["quarot"].debug["tensor_a"], tensor_a)
        assert torch.allclose(ctx_obj["quarot"].debug["tensor_b"], tensor_b)
        assert ctx_obj["quarot"].debug["same_key"] in {"value_a", "value_b"}


def _create_namespace_worker(config, start_event, namespace_key, payload):
    """Worker function to create namespace in child process."""
    ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        # Create new namespace in child process
        ns = ctx_obj.create_namespace(namespace_key)
        # Write data
        for key, value in payload.items():
            ns.debug[key] = value
            stored_value = ns.debug[key]
            if hasattr(value, "dtype") and hasattr(value, "shape"):
                import torch
                assert torch.allclose(stored_value, value)
            else:
                assert stored_value == value


def _read_namespace_worker(config, start_event, namespace_key, expected_values, tensor_keys):
    """Worker function to read namespace in child process."""
    ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        # Access namespace created by child process
        ns = ctx_obj[namespace_key]
        debug_namespace = ns.debug
        for key, expected in expected_values.items():
            if key in tensor_keys:
                import torch
                assert torch.allclose(debug_namespace.get(key), expected)
            else:
                assert debug_namespace.get(key) == expected


def test_context_factory_multi_process_create_namespace():
    """Test child process creating namespace via reconnection."""
    torch = pytest.importorskip("torch")
    factory = SharedContextFactory()
    parent_ctx = factory.create()
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        config = ctx_obj.get_connection_info()
        
        tensor_a = torch.tensor([1, 2], device="cpu")
        tensor_b = torch.tensor([3, 4], device="cpu")
        
        # Test: child processes create namespace via reconnection
        _run_two_processes(
            config,
            _create_namespace_worker,
            ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}),
            ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}),
        )
        
        # Main process reads namespace created by child processes
        assert "worker1_ns" in ctx_obj
        assert "worker2_ns" in ctx_obj
        assert ctx_obj["worker1_ns"].debug["key_a"] == "value_a"
        assert ctx_obj["worker2_ns"].debug["key_b"] == "value_b"
        assert torch.allclose(ctx_obj["worker1_ns"].debug["tensor_a"], tensor_a)
        assert torch.allclose(ctx_obj["worker2_ns"].debug["tensor_b"], tensor_b)
        
        # Test: another child process reads previously created namespace
        _run_two_processes(
            config,
            _read_namespace_worker,
            ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}, {"tensor_a"}),
            ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}, {"tensor_b"}),
        )


# ============================================================================
# Whitelist and Security Tests
# ============================================================================


def test_whitelist_basic_types():
    """Test that basic types are allowed in shared namespace."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # All basic types should work
        ns.state["string"] = "hello"
        ns.state["int"] = 42
        ns.state["float"] = 3.14
        ns.state["bool"] = True
        ns.state["bytes"] = b"data"
        ns.state["none"] = None
        
        assert ns.state["string"] == "hello"
        assert ns.state["int"] == 42
        assert ns.state["float"] == 3.14
        assert ns.state["bool"] is True
        assert ns.state["bytes"] == b"data"
        assert ns.state["none"] is None


def test_whitelist_collections():
    """Test that dict, list, tuple are allowed in shared namespace."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Dict with string keys
        ns.state["dict"] = {"a": 1, "b": 2, "c": [1, 2, 3]}
        assert ns.state["dict"] == {"a": 1, "b": 2, "c": [1, 2, 3]}
        
        # List
        ns.state["list"] = [1, "two", 3.0, True]
        assert ns.state["list"] == [1, "two", 3.0, True]
        
        # Tuple
        ns.state["tuple"] = (1, 2, 3)
        assert ns.state["tuple"] == (1, 2, 3)


def test_whitelist_tensor_cpu():
    """Test that CPU tensors are allowed in shared namespace."""
    torch = pytest.importorskip("torch")
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # CPU tensor should work
        tensor = torch.tensor([1, 2, 3], device="cpu")
        ns.state["tensor"] = tensor
        
        result = ns.state["tensor"]
        assert torch.allclose(result, tensor)


def test_whitelist_tensor_auto_cpu_conversion():
    """Test that device tensors are automatically moved to CPU with warning.
    
    Note: This test verifies the core functionality (auto-conversion to CPU).
    The warning message is logged via the unified logging system and will appear
    in test output, but we don't assert on it due to pytest logging capture limitations.
    """
    torch = pytest.importorskip("torch")
    
    # Skip if NPU is not available
    try:
        import torch_npu
        npu_available = torch.npu.is_available()
    except (ImportError, AttributeError):
        npu_available = False
    
    if not npu_available:
        pytest.skip("NPU not available")
    
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # NPU tensor should be automatically moved to CPU (with warning logged)
        tensor = torch.tensor([1, 2, 3], device="npu")
        original_device = str(tensor.device)
        
        # Store the tensor (should trigger auto-conversion and warning)
        ns.state["tensor"] = tensor
        
        # Verify that tensor was moved to CPU
        result = ns.state["tensor"]
        assert result.device.type == "cpu", \
            f"Expected CPU tensor, got {result.device}. Original was on {original_device}"
        assert torch.allclose(result, tensor.cpu()), \
            "Tensor values should match after CPU conversion"


def test_whitelist_nested_structures():
    """Test nested data structures with tensors in shared namespace."""
    torch = pytest.importorskip("torch")
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Nested structure with tensors
        data = {
            "config": {
                "learning_rate": 0.001,
                "batch_size": 32,
                "layers": [64, 128, 256]
            },
            "metrics": {
                "train": [0.9, 0.92, 0.95],
                "val": [0.85, 0.87, 0.89]
            },
            "tensors": {
                "weights": torch.randn(10, 10, device="cpu"),
                "biases": torch.zeros(10, device="cpu")
            }
        }
        
        ns.state["data"] = data
        result = ns.state["data"]
        
        assert result["config"]["learning_rate"] == 0.001
        assert result["config"]["layers"] == [64, 128, 256]
        assert torch.allclose(result["tensors"]["weights"], data["tensors"]["weights"])


def test_whitelist_reject_non_string_keys():
    """Test that non-string dictionary keys are rejected."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Non-string keys should be rejected
        with pytest.raises(TypeError, match="Dictionary keys must be strings"):
            ns.state["bad_dict"] = {1: "value"}  # int key
        
        with pytest.raises(TypeError, match="Dictionary keys must be strings"):
            ns.state["bad_dict"] = {("a", "b"): "value"}  # tuple key


def test_whitelist_reject_custom_objects():
    """Test that custom objects are rejected."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    class CustomObject:
        def __init__(self):
            self.value = 42
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Custom objects should be rejected
        with pytest.raises(TypeError, match="is not allowed in shared namespace"):
            ns.state["custom"] = CustomObject()


def test_nesting_depth_limit():
    """Test that nesting depth is limited to prevent stack overflow."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Create deeply nested structure (11 levels)
        deep = {"level": 0}
        current = deep
        for i in range(1, 12):
            current["nested"] = {"level": i}
            current = current["nested"]
        
        # Should reject structures exceeding max depth
        with pytest.raises(ValueError, match="Nesting depth exceeds maximum"):
            ns.state["too_deep"] = deep


def test_nesting_depth_within_limit():
    """Test that nesting within limit is allowed."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Create nested structure (9 levels - within limit)
        deep = {"level": 0}
        current = deep
        for i in range(1, 9):
            current["nested"] = {"level": i}
            current = current["nested"]
        
        # Should work fine
        ns.state["ok_depth"] = deep
        result = ns.state["ok_depth"]
        assert result["level"] == 0


def test_error_messages_include_path():
    """Test that error messages include the key path for debugging."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        class BadObject:
            pass
        
        # Error message should include the path
        with pytest.raises(TypeError, match="at 'state.data.config.obj'"):
            ns.state["data"] = {
                "config": {
                    "obj": BadObject()
                }
            }


def test_list_and_tuple_nesting():
    """Test nesting with lists and tuples."""
    factory = SharedContextFactory()
    ctx = factory.create()
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Mixed nesting with lists and tuples
        data = {
            "layers": [
                {"name": "layer1", "params": (64, 128)},
                {"name": "layer2", "params": (128, 256)},
            ],
            "config": (1, 2, [3, 4, {"key": "value"}])
        }
        
        ns.state["mixed"] = data
        result = ns.state["mixed"]
        
        assert result["layers"][0]["params"] == (64, 128)
        assert result["config"][2][2]["key"] == "value"
