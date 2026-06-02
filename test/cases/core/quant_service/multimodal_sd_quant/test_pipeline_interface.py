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
from contextlib import nullcontext

from msmodelslim.core.quant_service.multimodal_sd_v1.pipeline_interface import MultimodalPipelineInterface
from msmodelslim.utils.exception import ToDoError


# 定义一个完全实现所有抽象方法的基础测试类
class FullImplementedBase(MultimodalPipelineInterface):
    """完全实现所有抽象方法的基础类，用于测试"""

    # 实现IModel的抽象属性
    model_path = "mock_path"
    model_type = "mock_type"
    trust_remote_code = False

    # 实现PipelineInterface的抽象方法
    def handle_dataset(self, dataset, device=None):
        return []

    def init_model(self, device=None):
        return None  # 实际项目中是nn.Module，测试用None即可

    def generate_model_visit(self, model):
        # 生成器必须返回至少一个值，用空对象模拟
        yield object()

    def generate_model_forward(self, model, inputs):
        yield object()  # 同上

    def enable_kv_cache(self, model, need_kv_cache):
        pass  # 空实现

    # 实现MultimodalPipelineInterface的抽象方法（空实现，测试时会被重写）
    def inference_dump_calib_data(self, dataset=None, inference_config=None):
        pass

    def quantization_context(self):
        return nullcontext()

    def build_inference_config(self, raw_config=None):
        return raw_config or {}

    def configure_runtime(self, inference_config=None):
        pass


class TestMultimodalPipelineExceptions:
    """测试MultimodalPipelineInterface的异常抛出"""

    def test_inference_dump_calib_data_throws_todo_error(self):
        """测试inference_dump_calib_data未实现时的异常"""

        class TestSubclass(FullImplementedBase):
            # 重写方法，调用父类（MultimodalPipelineInterface）的实现
            def inference_dump_calib_data(self, dataset=None, inference_config=None):
                super(FullImplementedBase, self).inference_dump_calib_data(dataset, inference_config)

        # 实例化子类（此时不会报错，因为所有抽象方法都已实现）
        instance = TestSubclass()

        # 验证调用时抛出异常
        with pytest.raises(ToDoError) as exc_info:
            instance.inference_dump_calib_data()

        assert "This model does not support inference_dump_calib_data." in str(exc_info.value)

    def test_quantization_context_throws_todo_error(self):
        """测试quantization_context未实现时的异常"""

        class TestSubclass(FullImplementedBase):
            def quantization_context(self):
                super(FullImplementedBase, self).quantization_context()

        instance = TestSubclass()
        with pytest.raises(ToDoError) as exc_info:
            instance.quantization_context()

        assert "This model does not support quantization_context." in str(exc_info.value)

    def test_build_inference_config_throws_todo_error(self):
        """测试build_inference_config未实现时的异常"""

        class TestSubclass(FullImplementedBase):
            def build_inference_config(self, raw_config=None):
                super(FullImplementedBase, self).build_inference_config(raw_config)

        instance = TestSubclass()
        with pytest.raises(ToDoError) as exc_info:
            instance.build_inference_config({})

        assert "This model does not support build_inference_config." in str(exc_info.value)

    def test_configure_runtime_throws_todo_error(self):
        """测试configure_runtime未实现时的异常"""

        class TestSubclass(FullImplementedBase):
            def configure_runtime(self, inference_config=None):
                super(FullImplementedBase, self).configure_runtime(inference_config)

        instance = TestSubclass()
        with pytest.raises(ToDoError) as exc_info:
            instance.configure_runtime({})

        assert "This model does not support configure_runtime." in str(exc_info.value)

    def test_set_model_args_compat_wrapper(self):
        """迁移期 set_model_args 应调用 build + configure"""

        class TestSubclass(FullImplementedBase):
            def __init__(self):
                self.build_called = False
                self.configure_called = False

            def build_inference_config(self, raw_config=None):
                self.build_called = True
                return {"built": True}

            def configure_runtime(self, inference_config=None):
                self.configure_called = True
                assert inference_config == {"built": True}

        instance = TestSubclass()
        instance.set_model_args({"size": "720p"})
        assert instance.build_called
        assert instance.configure_called
