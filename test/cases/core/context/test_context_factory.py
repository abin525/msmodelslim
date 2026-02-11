#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import pytest
from collections.abc import MutableMapping

from msmodelslim.core.context.context_factory import ContextFactory
from msmodelslim.core.context.base import ContextManager, get_current_context
from msmodelslim.utils.exception import SchemaValidateError


class CustomInvalidType:
    """Custom class used to validate non-whitelist type rejection."""

    def __init__(self, name: str = "invalid") -> None:
        self.name = name


def test_context_factory_single_process():
    """Test local context factory for single-process scenarios."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("Quarot")
        assert isinstance(ctx_obj["Quarot"].state, MutableMapping)
        assert isinstance(ctx_obj["Quarot"].debug, MutableMapping)
        ctx_obj["Quarot"].state["foo"] = "bar"
        ctx_obj["Quarot"].debug["baz"] = 1
        assert ctx_obj["Quarot"].state["foo"] == "bar"
        assert ctx_obj["Quarot"].debug["baz"] == 1


def _debug_write_worker(shared_ctx, start_event, payload):
    """Worker function to write data to shared namespace."""
    with ContextManager(ctx=shared_ctx):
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


def _debug_read_worker(shared_ctx, start_event, expected_values, tensor_keys, same_values):
    """Worker function to read data from shared namespace."""
    with ContextManager(ctx=shared_ctx):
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


def _run_two_processes(shared_ctx, target, args_a, args_b):
    """Helper to run two child processes with shared context."""
    mp = pytest.importorskip("torch.multiprocessing")
    ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp

    start_event = ctx.Event()
    p1 = ctx.Process(
        target=target,
        args=(shared_ctx, start_event, *args_a),
    )
    p2 = ctx.Process(
        target=target,
        args=(shared_ctx, start_event, *args_b),
    )
    p1.start()
    p2.start()
    start_event.set()
    p1.join(timeout=30)
    p2.join(timeout=30)

    assert p1.exitcode == 0
    assert p2.exitcode == 0


def test_context_factory_multi_process_full_context():
    """Test multi-process read/write with parent-created namespace."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("quarot")
        tensor_a = torch.tensor([1, 2], device="cpu")
        tensor_b = torch.tensor([3, 4], device="cpu")
        _run_two_processes(
            parent_ctx,
            _debug_write_worker,
            ({"same_key": "value_a", "key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a},),
            ({"same_key": "value_b", "key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b},),
        )
        _run_two_processes(
            parent_ctx,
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


# ============================================================================
# Child Process Namespace Creation Tests
# ============================================================================


def _create_namespace_worker(shared_ctx, start_event, namespace_key, payload):
    """Worker function to create namespace in child process."""
    with ContextManager(ctx=shared_ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        # Create new namespace in child process
        ns = ctx_obj.create_namespace(namespace_key)
        # Write data to both state and debug
        for key, value in payload.items():
            ns.debug[key] = value
            ns.state[f"state_{key}"] = value
            # Validate write was successful
            stored_debug = ns.debug[key]
            stored_state = ns.state[f"state_{key}"]
            if hasattr(value, "dtype") and hasattr(value, "shape"):
                import torch
                assert torch.allclose(stored_debug, value)
                assert torch.allclose(stored_state, value)
            else:
                assert stored_debug == value
                assert stored_state == value


def _read_namespace_worker(shared_ctx, start_event, namespace_key, expected_values, tensor_keys):
    """Worker function to read namespace created by another child process."""
    with ContextManager(ctx=shared_ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        # Access namespace created by another child process
        ns = ctx_obj[namespace_key]
        # Read from debug
        for key, expected in expected_values.items():
            if key in tensor_keys:
                import torch
                assert torch.allclose(ns.debug.get(key), expected)
                assert torch.allclose(ns.state.get(f"state_{key}"), expected)
            else:
                assert ns.debug.get(key) == expected
                assert ns.state.get(f"state_{key}") == expected


def test_context_factory_multi_process_create_namespace():
    """Test child process creating namespace via reconnection.
    
    This test verifies:
    1. Child processes can create new namespaces
    2. Data written by child process is visible to parent
    3. Data written by one child is visible to other children
    """
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        tensor_a = torch.tensor([1, 2], device="cpu")
        tensor_b = torch.tensor([3, 4], device="cpu")
        
        # Test: child processes create namespace via reconnection
        _run_two_processes(
            parent_ctx,
            _create_namespace_worker,
            ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}),
            ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}),
        )
        
        # Main process can access namespaces created by child processes
        assert "worker1_ns" in ctx_obj
        assert "worker2_ns" in ctx_obj
        
        # Verify debug data
        assert ctx_obj["worker1_ns"].debug["key_a"] == "value_a"
        assert ctx_obj["worker2_ns"].debug["key_b"] == "value_b"
        assert torch.allclose(ctx_obj["worker1_ns"].debug["tensor_a"], tensor_a)
        assert torch.allclose(ctx_obj["worker2_ns"].debug["tensor_b"], tensor_b)
        
        # Verify state data
        assert ctx_obj["worker1_ns"].state["state_key_a"] == "value_a"
        assert ctx_obj["worker2_ns"].state["state_key_b"] == "value_b"
        
        # Test: another child process reads previously created namespace
        _run_two_processes(
            parent_ctx,
            _read_namespace_worker,
            ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}, {"tensor_a"}),
            ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}, {"tensor_b"}),
        )


def _child_create_then_read_worker(shared_ctx, start_event, create_ns_key, read_ns_key, payload):
    """Worker that creates a namespace then reads from another."""
    with ContextManager(ctx=shared_ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        
        # Create own namespace
        own_ns = ctx_obj.create_namespace(create_ns_key)
        own_ns.state["marker"] = f"created_by_{create_ns_key}"
        
        # Wait a bit for other process to create its namespace
        import time
        time.sleep(0.5)
        
        # Try to read namespace created by parent (should exist from config)
        if "parent_ns" in ctx_obj:
            parent_data = ctx_obj["parent_ns"].state.get("parent_marker")
            assert parent_data == "parent_was_here"


def _invalid_type_write_worker(shared_ctx, start_event, namespace_key, target_attr, result_queue):
    """Worker function to validate invalid type rejection on state/debug."""
    with ContextManager(ctx=shared_ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        ns = ctx_obj.create_namespace(namespace_key)
        try:
            getattr(ns, target_attr)["invalid"] = CustomInvalidType(target_attr)
        except SchemaValidateError as exc:
            result_queue.put((target_attr, True, str(exc)))
        else:
            result_queue.put((target_attr, False, ""))


def test_context_factory_child_inherits_parent_namespaces():
    """Test that child processes inherit namespaces created by parent."""
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        
        # Parent creates namespace before spawning children
        parent_ns = ctx_obj.create_namespace("parent_ns")
        parent_ns.state["parent_marker"] = "parent_was_here"
        parent_ns.debug["count"] = 42
        
        # Children should inherit parent's namespace and can create their own
        _run_two_processes(
            parent_ctx,
            _child_create_then_read_worker,
            ("child1_ns", "child2_ns", {"data": "from_child1"}),
            ("child2_ns", "child1_ns", {"data": "from_child2"}),
        )
        
        # Verify children created their namespaces
        assert "child1_ns" in ctx_obj
        assert "child2_ns" in ctx_obj
        assert ctx_obj["child1_ns"].state["marker"] == "created_by_child1_ns"
        assert ctx_obj["child2_ns"].state["marker"] == "created_by_child2_ns"


def test_context_factory_multi_process_rejects_non_whitelist_custom_type():
    """Test both state/debug reject custom invalid type in multi-process."""
    mp = pytest.importorskip("torch.multiprocessing")
    mp_ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        ctx_obj = get_current_context()
        ctx_obj.create_namespace("invalid_type_ns")

        start_event = mp_ctx.Event()
        result_queue = mp_ctx.Queue()
        p_state = mp_ctx.Process(
            target=_invalid_type_write_worker,
            args=(parent_ctx, start_event, "invalid_type_ns", "state", result_queue),
        )
        p_debug = mp_ctx.Process(
            target=_invalid_type_write_worker,
            args=(parent_ctx, start_event, "invalid_type_ns", "debug", result_queue),
        )

        p_state.start()
        p_debug.start()
        start_event.set()
        p_state.join(timeout=30)
        p_debug.join(timeout=30)

        assert p_state.exitcode == 0
        assert p_debug.exitcode == 0

        results = {}
        for _ in range(2):
            target_attr, rejected, message = result_queue.get(timeout=5)
            results[target_attr] = (target_attr, rejected, message)
        assert results["state"][1] is True
        assert "Unsupported value type" in results["state"][2]
        assert results["debug"][1] is True
        assert "Unsupported value type" in results["debug"][2]


# ============================================================================
# Basic Data Type Tests
# ============================================================================


def test_shared_namespace_basic_types():
    """Test that basic types work in shared namespace."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=True)
    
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


def test_shared_namespace_collections():
    """Test that dict, list, tuple work in shared namespace."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=True)
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # Dict
        ns.state["dict"] = {"a": 1, "b": 2, "c": [1, 2, 3]}
        assert ns.state["dict"] == {"a": 1, "b": 2, "c": [1, 2, 3]}
        
        # List
        ns.state["list"] = [1, "two", 3.0, True]
        assert ns.state["list"] == [1, "two", 3.0, True]
        
        # Tuple
        ns.state["tuple"] = (1, 2, 3)
        assert ns.state["tuple"] == (1, 2, 3)


def test_shared_namespace_tensors():
    """Test that tensors work in shared namespace."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    ctx = factory.create(is_distributed=True)
    
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        
        # CPU tensor should work
        tensor = torch.tensor([1, 2, 3], device="cpu")
        ns.state["tensor"] = tensor
        
        result = ns.state["tensor"]
        assert torch.allclose(result, tensor)


def test_shared_namespace_nested_structures():
    """Test nested data structures with tensors in shared namespace."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    ctx = factory.create(is_distributed=True)
    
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


def test_shared_namespace_state_rejects_non_whitelist_custom_type():
    """Test state rejects non-whitelist custom class instances."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)

    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        with pytest.raises(SchemaValidateError, match="Unsupported value type"):
            ns.state["invalid"] = CustomInvalidType("state")


def test_shared_namespace_debug_rejects_non_whitelist_custom_type():
    """Test debug rejects non-whitelist custom class instances."""
    factory = ContextFactory()
    ctx = factory.create(is_distributed=False)

    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        with pytest.raises(SchemaValidateError, match="Unsupported value type"):
            ns.debug["invalid"] = CustomInvalidType("debug")
