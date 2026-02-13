#!/usr/bin/env python
# -*- coding: UTF-8 -*-
"""
-------------------------------------------------------------------------
MindStudio - Mulan PSL v2. See http://license.coscl.org.cn/MulanPSL2
-------------------------------------------------------------------------
"""

import pytest

from msmodelslim.core.context.context_factory import ContextFactory
from msmodelslim.core.context.base import ContextManager, get_current_context
from msmodelslim.utils.exception import SchemaValidateError


class CustomInvalidType:
    def __init__(self, name: str = "invalid") -> None:
        self.name = name


def _run_two(shared_ctx, target, args_a, args_b):
    mp = pytest.importorskip("torch.multiprocessing")
    ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp
    ev = ctx.Event()
    p1 = ctx.Process(target=target, args=(shared_ctx, ev, *args_a))
    p2 = ctx.Process(target=target, args=(shared_ctx, ev, *args_b))
    p1.start(); p2.start(); ev.set(); p1.join(timeout=30); p2.join(timeout=30)
    assert p1.exitcode == 0 and p2.exitcode == 0


def _worker_write_debug(shared_ctx, ev, payload):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        for k, v in payload.items():
            o["quarot"].debug[k] = v
            if k != "same_key":
                x = o["quarot"].debug[k]
                assert (__import__("torch").allclose(x, v) if hasattr(v, "shape") else x == v)


def _worker_read_debug(shared_ctx, ev, expected, tensor_keys, same_vals):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        d = o["quarot"].debug
        for k, exp in expected.items():
            assert (__import__("torch").allclose(d.get(k), exp) if k in tensor_keys else d.get(k) == exp)
        assert d.get("same_key") in same_vals


def test_multi_process_parent_namespace():
    """Parent creates namespace; two procs write, two read; parent verifies."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        obj = get_current_context()
        obj.create_namespace("quarot")
        ta, tb = torch.tensor([1, 2], device="cpu"), torch.tensor([3, 4], device="cpu")
        _run_two(parent_ctx, _worker_write_debug,
                 ({"same_key": "a", "key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": ta},),
                 ({"same_key": "b", "key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tb},))
        _run_two(parent_ctx, _worker_read_debug,
                 ({"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": ta}, {"tensor_a"}, {"a", "b"}),
                 ({"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tb}, {"tensor_b"}, {"a", "b"}))
        d = obj["quarot"].debug
        assert d["key_a"] == "value_a" and d["key_b"] == "value_b"
        assert d["dict_a"] == {"k": "v"} and d["dict_b"] == {"x": 1}
        assert __import__("torch").allclose(d["tensor_a"], ta) and __import__("torch").allclose(d["tensor_b"], tb)
        assert d["same_key"] in {"a", "b"}


def _worker_create_ns(shared_ctx, ev, ns_key, payload):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        ns = o.create_namespace(ns_key)
        for k, v in payload.items():
            ns.debug[k] = v
            ns.state[f"state_{k}"] = v
            st = ns.state[f"state_{k}"]
            assert (__import__("torch").allclose(st, v) if hasattr(v, "shape") else st == v)


def _worker_read_ns(shared_ctx, ev, ns_key, expected, tensor_keys):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        ns = o[ns_key]
        for k, exp in expected.items():
            assert (__import__("torch").allclose(ns.debug.get(k), exp) if k in tensor_keys else ns.debug.get(k) == exp)
            assert (__import__("torch").allclose(ns.state.get(f"state_{k}"), exp) if k in tensor_keys else ns.state.get(f"state_{k}") == exp)


def _worker_create_and_read_parent(shared_ctx, ev, create_key, _read_key, _payload):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        ns = o.create_namespace(create_key)
        ns.state["marker"] = f"created_by_{create_key}"
        __import__("time").sleep(0.5)
        if "parent_ns" in o:
            assert o["parent_ns"].state.get("parent_marker") == "parent_was_here"


def test_multi_process_child_namespaces_and_inheritance():
    """Child processes create namespaces; inherit parent ns; cross-read."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        obj = get_current_context()
        obj.create_namespace("parent_ns").state["parent_marker"] = "parent_was_here"
        obj["parent_ns"].debug["count"] = 42
        ta, tb = torch.tensor([1, 2], device="cpu"), torch.tensor([3, 4], device="cpu")
        _run_two(parent_ctx, _worker_create_ns,
                 ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": ta}),
                 ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tb}))
        assert "worker1_ns" in obj and "worker2_ns" in obj
        assert obj["worker1_ns"].debug["key_a"] == "value_a" and obj["worker2_ns"].debug["key_b"] == "value_b"
        assert obj["worker1_ns"].state["state_key_a"] == "value_a" and obj["worker2_ns"].state["state_key_b"] == "value_b"
        _run_two(parent_ctx, _worker_read_ns,
                 ("worker1_ns", {"key_a": "value_a", "dict_a": {"k": "v"}, "tensor_a": ta}, {"tensor_a"}),
                 ("worker2_ns", {"key_b": "value_b", "dict_b": {"x": 1}, "tensor_b": tb}, {"tensor_b"}))
        _run_two(parent_ctx, _worker_create_and_read_parent,
                 ("child1_ns", "child2_ns", {}), ("child2_ns", "child1_ns", {}))
        assert obj["child1_ns"].state["marker"] == "created_by_child1_ns" and obj["child2_ns"].state["marker"] == "created_by_child2_ns"


def _worker_invalid_type(shared_ctx, ev, ns_key, attr, queue):
    with ContextManager(ctx=shared_ctx):
        o = get_current_context()
        ev.wait(timeout=10)
        ns = o.create_namespace(ns_key)
        try:
            getattr(ns, attr)["x"] = CustomInvalidType(attr)
            queue.put((attr, False, ""))
        except SchemaValidateError as e:
            queue.put((attr, True, str(e)))


def test_multi_process_rejects_non_whitelist_type():
    """State and debug reject custom type in child process."""
    mp = pytest.importorskip("torch.multiprocessing")
    ctx = mp.get_context("spawn") if hasattr(mp, "get_context") else mp
    factory = ContextFactory()
    parent_ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=parent_ctx):
        get_current_context().create_namespace("invalid_ns")
        ev, q = ctx.Event(), ctx.Queue()
        p1 = ctx.Process(target=_worker_invalid_type, args=(parent_ctx, ev, "invalid_ns", "state", q))
        p2 = ctx.Process(target=_worker_invalid_type, args=(parent_ctx, ev, "invalid_ns", "debug", q))
        p1.start(); p2.start(); ev.set(); p1.join(timeout=30); p2.join(timeout=30)
        assert p1.exitcode == 0 and p2.exitcode == 0
        res = {}
        for _ in range(2):
            attr, rejected, msg = q.get(timeout=5)
            res[attr] = (attr, rejected, msg)
        for attr in ("state", "debug"):
            assert res[attr][1] is True and "Unsupported value type" in res[attr][2]


def test_shared_namespace_all_supported_types():
    """Basic types, collections, tensors, nested structures in shared namespace."""
    torch = pytest.importorskip("torch")
    factory = ContextFactory()
    ctx = factory.create(is_distributed=True)
    with ContextManager(ctx=ctx):
        ns = ctx.create_namespace("test")
        ns.state["string"] = "hello"
        ns.state["int"] = 42
        ns.state["float"] = 3.14
        ns.state["bool"] = True
        ns.state["bytes"] = b"data"
        ns.state["none"] = None
        ns.state["dict"] = {"a": 1, "c": [1, 2, 3]}
        ns.state["list"] = [1, "two", 3.0, True]
        ns.state["tuple"] = (1, 2, 3)
        t = torch.tensor([1, 2, 3], device="cpu")
        ns.state["tensor"] = t
        nested = {"config": {"lr": 0.001, "layers": [64, 128]}, "weights": torch.randn(10, 10, device="cpu")}
        ns.state["nested"] = nested
        assert ns.state["string"] == "hello" and ns.state["int"] == 42 and ns.state["float"] == 3.14
        assert ns.state["bool"] is True and ns.state["bytes"] == b"data" and ns.state["none"] is None
        assert ns.state["dict"] == {"a": 1, "c": [1, 2, 3]} and ns.state["list"] == [1, "two", 3.0, True]
        assert ns.state["tuple"] == (1, 2, 3) and torch.allclose(ns.state["tensor"], t)
        r = ns.state["nested"]
        assert r["config"]["lr"] == 0.001 and torch.allclose(r["weights"], nested["weights"])
