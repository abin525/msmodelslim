#!/usr/bin/env python
# -*- coding: UTF-8 -*-

import unittest
import time
from typing import List

import torch
from torch import nn

from msmodelslim.core.runner.pausable_forward import CONTINUE_FORWARD, PausableForward, pausable_forward
from msmodelslim.utils.exception import InvalidModelError, ModelslimTimeoutError


class PauseBlock(nn.Module):
    def __init__(self, delta: float = 1.0):
        super().__init__()
        self.delta = delta

    def forward(self, x):
        return x + self.delta


class OtherBlock(nn.Module):
    def forward(self, x):
        return x * 2


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block0 = PauseBlock(1.0)
        self.block1 = OtherBlock()
        self.block2 = PauseBlock(3.0)

    def forward(self, x):
        x = self.block0(x)
        x = self.block1(x)
        x = self.block2(x)
        return x


class LazyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 4, bias=False)

    def forward(self, hidden, **kwargs):
        return (self.lin(hidden),)


class LazyLM(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.layers = nn.ModuleList([LazyDecoder() for _ in range(n)])

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden)[0]
        return hidden


def _drive(gen, feedback=None) -> List[str]:
    names: List[str] = []
    try:
        req = next(gen)
        while True:
            names.append(req.name)
            value = feedback if feedback is not None else torch.tensor(0.0)
            req = gen.send(value)
    except StopIteration:
        pass
    return names


class TestPausableForwardInit(unittest.TestCase):
    def test_init_requires_pause_spec(self):
        with self.assertRaises(InvalidModelError):
            PausableForward(nn.Linear(1, 1), pause_at=[])

    def test_init_rejects_invalid_spec(self):
        with self.assertRaises(InvalidModelError):
            PausableForward(DummyModel(), pause_at=123)

    def test_init_accepts_block_type(self):
        self.assertIsNotNone(PausableForward(DummyModel(), pause_at=PauseBlock))


class TestPausableForwardRun(unittest.TestCase):
    def test_yields_by_block_name(self):
        gen = PausableForward(DummyModel(), pause_at=["block0", "block2"])(
            forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["block0", "block2"])

    def test_yields_by_block_type(self):
        gen = PausableForward(DummyModel(), pause_at=PauseBlock)(
            forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["block0", "block2"])

    def test_mixed_specs_and_name_prefix(self):
        gen = PausableForward(
            DummyModel(), pause_at=[PauseBlock, "block1"], name_prefix="model"
        )(forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["model.block0", "model.block1", "model.block2"])

    def test_functional_entry(self):
        gen = pausable_forward(DummyModel(), pause_at=PauseBlock, forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["block0", "block2"])

    def test_functional_entry_with_forward_kwargs(self):
        gen = pausable_forward(
            DummyModel(), forward_kwargs={"x": torch.tensor(0.0)}, pause_at=PauseBlock)
        self.assertEqual(_drive(gen), ["block0", "block2"])

    def test_yields_by_class_glob(self):
        gen = PausableForward(DummyModel(), pause_at="class:*Block")(
            forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["block0", "block1", "block2"])

    def test_yields_by_class_name_exact(self):
        gen = PausableForward(DummyModel(), pause_at="class:PauseBlock")(
            forward_args=(torch.tensor(0.0),))
        self.assertEqual(_drive(gen), ["block0", "block2"])

    def test_yields_by_path_glob(self):
        gen = PausableForward(LazyLM(4), pause_at="layers.*")(
            forward_args=(torch.ones(1, 4),))
        self.assertEqual(_drive(gen, feedback=torch.zeros(1, 4)),
                         [f"layers.{i}" for i in range(4)])

    def test_skip_injection_feeds_next_block(self):
        # send() output of block0 must reach block2 through the native forward.
        gen = PausableForward(DummyModel(), pause_at=PauseBlock)(
            forward_args=(torch.tensor(0.0),))
        req = next(gen)  # block0, input 0.0
        self.assertEqual(req.name, "block0")
        req = gen.send(torch.tensor(10.0))  # inject block0 output = 10.0
        # block1 (OtherBlock, not paused) doubles -> 20.0 is block2's input
        self.assertEqual(req.name, "block2")
        self.assertTrue(torch.allclose(req.args[0], torch.tensor(20.0)))
        try:
            gen.send(req.module(*req.args, **req.kwargs))
        except StopIteration:
            pass

    def test_continue_decision_runs_native_block_when_output_is_not_replaced(self):
        generator = PausableForward(DummyModel(), pause_at=PauseBlock)(
            forward_args=(torch.tensor(0.0),)
        )
        request = next(generator)

        request = generator.send(CONTINUE_FORWARD)

        self.assertEqual(request.name, "block2")
        self.assertTrue(torch.allclose(request.args[0], torch.tensor(2.0)))
        generator.close()

    def test_processor_forward_passes_through(self):
        call_count = {"n": 0}

        class CountingBlock(nn.Module):
            def forward(self, x):
                call_count["n"] += 1
                return x + 1.0

        class SingleModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.block0 = CountingBlock()

            def forward(self, x):
                return self.block0(x)

        gen = PausableForward(SingleModel(), pause_at="block0")(
            forward_args=(torch.tensor(0.0),))
        req = next(gen)
        out = req.module(*req.args, **req.kwargs)
        try:
            gen.send(out)
        except StopIteration:
            pass
        self.assertEqual(call_count["n"], 1)

    def test_lazy_placeholder_in_place_materialize(self):
        # Simulate the placeholder+in-place-modify pattern used for layer-wise
        # loading: full-size ModuleList, meta placeholders materialised on pause
        # and offloaded back to meta after processing.
        n = 4
        model = LazyLM(n)
        hidden0 = torch.ones(1, 4)
        expected = model(hidden0).detach().clone()  # ground truth before meta-ising

        disk = [{k: v.clone() for k, v in model.layers[i].state_dict().items()} for i in range(n)]
        for i in range(n):
            model.layers[i].to("meta")

        materialized: List[int] = []

        def on_pause(capture):
            idx = int(capture.block_name.rsplit(".", 1)[-1])
            capture.module.load_state_dict(disk[idx], assign=True)  # in-place materialize
            materialized.append(idx)

        names: List[str] = []
        last_out = None
        gen = pausable_forward(model, pause_at=LazyDecoder, on_pause=on_pause, forward_args=(hidden0,))
        try:
            req = next(gen)
            while True:
                names.append(req.name)
                self.assertEqual(next(req.module.parameters()).device.type, "cpu")  # materialized
                last_out = req.module(*req.args, **req.kwargs)
                req.module.to("meta")  # simulate runner offload after processing
                req = gen.send(last_out)
        except StopIteration:
            pass

        self.assertEqual(names, [f"layers.{i}" for i in range(n)])
        self.assertEqual(materialized, list(range(n)))
        # every layer released back to meta
        for i in range(n):
            self.assertEqual(next(model.layers[i].parameters()).device.type, "meta")
        # skip-injection reproduced the native forward result
        self.assertTrue(torch.allclose(last_out[0], expected))

    def test_early_close_unwinds_without_error(self):
        # Closing the generator after the first block must not run the model
        # tail nor surface a worker error.
        model = LazyLM(4)
        gen = pausable_forward(model, pause_at=LazyDecoder, forward_args=(torch.ones(1, 4),))
        req = next(gen)
        self.assertEqual(req.name, "layers.0")
        gen.close()  # abandon before the remaining blocks / tail
        # A fresh run still works (state restored).
        gen2 = pausable_forward(model, pause_at=LazyDecoder, forward_args=(torch.ones(1, 4),))
        self.assertEqual(_drive(gen2, feedback=torch.zeros(1, 4)),
                         [f"layers.{i}" for i in range(4)])

    def test_call_disables_worker_grad_when_outer_context_is_no_grad(self):
        grad_states = []

        class GradStateBlock(nn.Module):
            def forward(self, hidden):
                grad_states.append(torch.is_grad_enabled())
                return hidden

        class GradStateModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.pause = PauseBlock()
                self.tail = GradStateBlock()

            def forward(self, hidden):
                return self.tail(self.pause(hidden))

        with torch.no_grad():
            gen = pausable_forward(
                GradStateModel(),
                pause_at=PauseBlock,
                forward_args=(torch.ones(1),),
            )
            request = next(gen)
            with self.assertRaises(StopIteration):
                gen.send(request.module(*request.args, **request.kwargs))

        self.assertEqual(grad_states, [False])

    def test_double_call_raises(self):
        pf = PausableForward(DummyModel(), pause_at="block0")
        gen = pf(forward_args=(torch.tensor(0.0),))
        next(gen)
        with self.assertRaises(InvalidModelError):
            list(pf(forward_args=(torch.tensor(0.0),)))
        try:
            gen.send(torch.tensor(0.0))
        except StopIteration:
            pass

    def test_call_yields_isolated_identity_when_shared_model_has_multiple_samples(self):
        model = DummyModel()
        first = PausableForward(
            model,
            pause_at=PauseBlock,
            run_id="run-0",
            sample_id="sample-0",
            wait_timeout_s=1.0,
            join_timeout_s=1.0,
        )
        second = PausableForward(
            model,
            pause_at=PauseBlock,
            run_id="run-1",
            sample_id="sample-1",
            wait_timeout_s=1.0,
            join_timeout_s=1.0,
        )
        first_generator = first(forward_args=(torch.tensor(0.0),))
        second_generator = second(forward_args=(torch.tensor(1.0),))

        first_request = next(first_generator)
        second_request = next(second_generator)

        self.assertEqual(
            (first_request.run_id, first_request.sample_id, first_request.target_id, first_request.occurrence),
            ("run-0", "sample-0", "block0#0", 0),
        )
        self.assertEqual(
            (second_request.run_id, second_request.sample_id, second_request.target_id, second_request.occurrence),
            ("run-1", "sample-1", "block0#0", 0),
        )

        first_request = first_generator.send(torch.tensor(10.0))
        second_request = second_generator.send(torch.tensor(20.0))
        self.assertEqual((first_request.name, first_request.occurrence), ("block2", 0))
        self.assertEqual((second_request.name, second_request.occurrence), ("block2", 0))
        with self.assertRaises(StopIteration):
            first_generator.send(torch.tensor(30.0))
        with self.assertRaises(StopIteration):
            second_generator.send(torch.tensor(40.0))
        self.assertFalse(first.has_live_worker)
        self.assertFalse(second.has_live_worker)
        self.assertFalse(any(getattr(module, "_pausable_forward_patch_state", None) for module in model.modules()))

    def test_cancel_stops_worker_and_removes_hooks_when_worker_is_paused(self):
        model = DummyModel()
        pausable = PausableForward(
            model,
            pause_at=PauseBlock,
            run_id="run-cancel",
            sample_id="sample-cancel",
            wait_timeout_s=1.0,
            join_timeout_s=1.0,
        )
        generator = pausable(forward_args=(torch.tensor(0.0),))
        next(generator)

        pausable.cancel()
        generator.close()

        self.assertFalse(pausable.has_live_worker)
        self.assertFalse(any(getattr(module, "_pausable_forward_patch_state", None) for module in model.modules()))

    def test_call_raises_worker_error_and_cleans_resources_when_native_forward_fails(self):
        class FailingModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = PauseBlock()

            def forward(self, hidden):
                self.block(hidden)
                raise RuntimeError("native forward failed")

        model = FailingModel()
        pausable = PausableForward(
            model,
            pause_at=PauseBlock,
            run_id="run-error",
            sample_id="sample-error",
            wait_timeout_s=1.0,
            join_timeout_s=1.0,
        )
        generator = pausable(forward_args=(torch.tensor(0.0),))
        request = next(generator)

        with self.assertRaisesRegex(RuntimeError, "native forward failed"):
            generator.send(request.module(*request.args, **request.kwargs))

        self.assertFalse(pausable.has_live_worker)
        self.assertFalse(any(getattr(module, "_pausable_forward_patch_state", None) for module in model.modules()))

    def test_call_raises_timeout_and_cleans_resources_when_consumer_stalls(self):
        model = DummyModel()
        pausable = PausableForward(
            model,
            pause_at=PauseBlock,
            run_id="run-timeout",
            sample_id="sample-timeout",
            wait_timeout_s=0.02,
            join_timeout_s=1.0,
        )
        generator = pausable(forward_args=(torch.tensor(0.0),))
        request = next(generator)
        time.sleep(0.05)

        with self.assertRaisesRegex(
            ModelslimTimeoutError,
            r"run_id=run-timeout.*sample_id=sample-timeout.*target=block0#0",
        ):
            generator.send(request.module(*request.args, **request.kwargs))

        self.assertFalse(pausable.has_live_worker)
        self.assertFalse(any(getattr(module, "_pausable_forward_patch_state", None) for module in model.modules()))


if __name__ == "__main__":
    unittest.main()
