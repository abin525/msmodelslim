#!/usr/bin/env python
# -*- coding: UTF-8 -*-
import unittest
from unittest.mock import Mock, patch

from msmodelslim.core.base.protocol import ProcessRequest, DataUnit
from msmodelslim.core.runner.generated_runner import (
    GeneratedRunner,
    GeneratedProcessUnit,
    init_pipeline_generators,
    advance_pipeline_generators,
)


class TestGeneratedRunnerRefactor(unittest.TestCase):
    def _make_request(self, name):
        return ProcessRequest(name=name, module=Mock(), args=(), kwargs={})

    def test_shared_generators_one_per_data(self):
        adapter = Mock()
        adapter.generate_model_forward.side_effect = lambda model, data: iter([self._make_request(str(data))])
        model = Mock()
        model.parameters.return_value = iter([Mock(device="cpu")])

        with (
            patch("msmodelslim.core.runner.generated_runner.get_input_datas", return_value=["d0", "d1", "d2"]),
            patch("msmodelslim.core.runner.generated_runner.to_device", side_effect=lambda d, _dev: d),
        ):
            gens = init_pipeline_generators(adapter, model, ["d0", "d1", "d2"], use_forward_pipeline=True)

        self.assertEqual(len(gens), 3)
        self.assertEqual(adapter.generate_model_forward.call_count, 3)
        adapter.generate_model_visit.assert_not_called()

    def test_visit_mode_single_generator(self):
        adapter = Mock()
        adapter.generate_model_visit.return_value = iter([self._make_request("v0")])
        gens = init_pipeline_generators(adapter, Mock(), None, use_forward_pipeline=False)
        self.assertEqual(len(gens), 1)

    def test_pre_run_before_generator_init(self):
        order = []
        adapter = Mock()
        processor = Mock()
        processor.is_data_free.return_value = True
        processor.pre_run.side_effect = lambda: order.append("pre_run")
        unit = GeneratedProcessUnit(model=Mock(), processor=processor, data_recorder=DataUnit(None, None))
        runner = GeneratedRunner(adapter)

        def fake_init(*args, **kwargs):
            order.append("init_generators")

            def empty_gen():
                return
                yield  # pragma: no cover

            return [empty_gen()]

        with patch("msmodelslim.core.runner.generated_runner.init_pipeline_generators", side_effect=fake_init):
            runner.generated_schedule([unit], DataUnit(None, None), Mock(), calib_data=None)
        self.assertEqual(order, ["pre_run", "init_generators"])

    def test_schedule_runs_all_processors_on_same_batch(self):
        adapter = Mock()

        def visit_gen(model):
            yield self._make_request("layer0")
            yield self._make_request("layer1")

        adapter.generate_model_visit.return_value = visit_gen(None)
        p1, p2 = Mock(), Mock()
        p1.is_data_free.return_value = True
        p2.is_data_free.return_value = True
        u1 = GeneratedProcessUnit(model=Mock(), processor=p1, data_recorder=DataUnit(None, None))
        u2 = GeneratedProcessUnit(model=Mock(), processor=p2, data_recorder=DataUnit(None, None))
        GeneratedRunner(adapter).generated_schedule([u1, u2], DataUnit(None, None), Mock(), calib_data=None)
        self.assertEqual(p1.preprocess.call_count, 2)
        self.assertEqual(p2.preprocess.call_count, 2)
        names = [c.args[0].name for c in p1.preprocess.call_args_list]
        self.assertEqual(names, ["layer0", "layer1"])

    def test_advance_generators_exhausted(self):
        def g():
            yield self._make_request("only")

        gen = g()
        self.assertIsNotNone(advance_pipeline_generators([gen], [None]))
        self.assertIsNone(advance_pipeline_generators([gen], [None]))


if __name__ == "__main__":
    unittest.main()
