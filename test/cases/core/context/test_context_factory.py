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
        assert isinstance(ctx_obj["Quarot"]["state"], dict)
        assert isinstance(ctx_obj["Quarot"]["debug"], dict)
        ctx_obj["Quarot"]["state"]["foo"] = "bar"
        ctx_obj["Quarot"]["debug"]["baz"] = 1
        assert ctx_obj["Quarot"]["state"]["foo"] == "bar"
        assert ctx_obj["Quarot"]["debug"]["baz"] == 1


def _debug_write_worker(config, start_event, payload):
    ctx = SharedContextFactory.create_from_config(config)
    with ContextManager(ctx=ctx):
        ctx_obj = get_current_context()
        start_event.wait(timeout=10)
        for key, value in payload.items():
            ctx_obj["quarot"]["debug"][key] = value
            stored_value = ctx_obj["quarot"]["debug"][key]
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
        debug_namespace = ctx_obj["quarot"]["debug"]
        for key, expected in expected_values.items():
            if key in tensor_keys:
                import torch
                assert torch.allclose(debug_namespace.get(key), expected)
            else:
                assert debug_namespace.get(key) == expected
        assert ctx_obj["quarot"]["debug"].get("same_key") in same_values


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
    
        assert ctx_obj["quarot"]["debug"]["key_a"] == "value_a"
        assert ctx_obj["quarot"]["debug"]["key_b"] == "value_b"
        assert ctx_obj["quarot"]["debug"]["dict_a"] == {"k": "v"}
        assert ctx_obj["quarot"]["debug"]["dict_b"] == {"x": 1}
        assert torch.allclose(ctx_obj["quarot"]["debug"]["tensor_a"], tensor_a)
        assert torch.allclose(ctx_obj["quarot"]["debug"]["tensor_b"], tensor_b)
        assert ctx_obj["quarot"]["debug"]["same_key"] in {"value_a", "value_b"}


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
            ns["debug"][key] = value
            stored_value = ns["debug"][key]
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
        debug_namespace = ns["debug"]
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
        assert ctx_obj["worker1_ns"]["debug"]["key_a"] == "value_a"
        assert ctx_obj["worker2_ns"]["debug"]["key_b"] == "value_b"
        assert torch.allclose(ctx_obj["worker1_ns"]["debug"]["tensor_a"], tensor_a)
        assert torch.allclose(ctx_obj["worker2_ns"]["debug"]["tensor_b"], tensor_b)
        
        # Test: another child process reads previously created namespace
        _run_two_processes(
            config,
            _read_namespace_worker,
            ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": tensor_a}, {"tensor_a"}),
            ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tensor_b}, {"tensor_b"}),
        )
