#!/usr/bin/env python
# -*- coding: UTF-8 -*-

from msmodelslim.model.wan2_2.base_model_adapter import Wan2_2BaseModelAdapter


class TestNamespaceToArgv:
    @staticmethod
    def test_skips_tuple_sample_guide_scale():
        argv = Wan2_2BaseModelAdapter._namespace_to_argv({
            "task": "t2v-A14B",
            "sample_guide_scale": (3.0, 4.0),
            "convert_model_dtype": True,
        })
        joined = " ".join(argv)
        assert "sample_guide_scale" not in joined
        assert "3.0" not in joined or "sample_guide_scale" not in joined
        assert "--convert_model_dtype" in argv
        assert "--task" in argv and "t2v-A14B" in argv
