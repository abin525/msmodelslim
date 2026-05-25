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

import sys
import argparse
import tempfile
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch, call

import torch
import pytest

from msmodelslim.infra.dataset_loader.vlm_dataset_loader import VlmCalibSample
from msmodelslim.model.hunyuan_video.model_adapter import (
    HunyuanVideoModelAdapter, InvalidModelError,
    SchemaValidateError, UnsupportedError
)
from msmodelslim.model.hunyuan_video.constants import PLACEHOLDER_PROMPT, TASK_CONFIG


@pytest.fixture(autouse=True)
def mock_hyvideo_modules(monkeypatch):
    """统一模拟所有hunyuan video相关模块"""
    mock_modules = [
        'hyvideo', 'hyvideo.config', 'hyvideo.constants', 'hyvideo.modules.models',
        'hyvideo.inference', 'hyvideo.utils.file_utils'
    ]

    original_modules = {mod: sys.modules.get(mod) for mod in mock_modules}
    for module_path in mock_modules:
        sys.modules[module_path] = MagicMock()

    # 配置关键模块
    hyvideo_constants = sys.modules['hyvideo.constants']
    hyvideo_constants.PRECISIONS = ['fp32', 'fp16', 'bf16']
    hyvideo_constants.VAE_PATH = {'884-16c-hy': '/fake/vae/path'}
    hyvideo_constants.TEXT_ENCODER_PATH = {'llm': '/fake/text/encoder'}
    hyvideo_constants.TOKENIZER_PATH = {'llm': '/fake/tokenizer'}
    hyvideo_constants.PROMPT_TEMPLATE = ['dit-llm-encode', 'dit-llm-encode-video']

    hyvideo_models = sys.modules['hyvideo.modules.models']
    hyvideo_models.HUNYUAN_VIDEO_CONFIG = {
        'HYVideo-T/2-cfgdistill': Mock()
    }

    # 模拟HunyuanVideoSampler
    mock_sampler = MagicMock()
    mock_sampler.pipeline = MagicMock()
    mock_sampler.pipeline.transformer = MagicMock()
    mock_sampler.predict = MagicMock(return_value=MagicMock())

    hyvideo_inference = sys.modules['hyvideo.inference']
    hyvideo_inference.HunyuanVideoSampler = MagicMock()
    hyvideo_inference.HunyuanVideoSampler.from_pretrained = MagicMock(return_value=mock_sampler)

    def _default_parse_args(namespace=None):
        ns = argparse.Namespace(
            model_base="ckpts",
            prompt=PLACEHOLDER_PROMPT,
            save_path="./results",
            save_path_suffix="",
            infer_steps=50,
            batch_size=1,
            seed=42,
            video_size=(720, 1280),
            video_length=129,
            neg_prompt=None,
            cfg_scale=1.0,
            num_videos=1,
            flow_shift=7.0,
            embedded_cfg_scale=6.0,
            ulysses_degree=1,
            ring_degree=1,
            vae_parallel=False,
            use_cache=False,
            use_cache_double=False,
            use_attentioncache=False,
            vae="884-16c-hy",
            latent_channels=16,
        )
        return ns

    sys.modules['hyvideo.config'].parse_args = _default_parse_args

    yield

    # 恢复原始模块
    for mod, original in original_modules.items():
        if original is not None:
            sys.modules[mod] = original
        else:
            if mod in sys.modules:
                del sys.modules[mod]


@pytest.fixture
def mock_env(monkeypatch):
    """环境变量模拟"""
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")


@pytest.fixture
def temp_model_dir():
    """创建临时模型目录"""
    with tempfile.TemporaryDirectory() as temp_dir:
        model_base = Path(temp_dir)
        # 创建必要的子目录结构
        (model_base / "hunyuan-video-t2v-720p" / "transformers").mkdir(parents=True)
        (model_base / "vae").mkdir(parents=True)
        (model_base / "text_encoder").mkdir(parents=True)
        (model_base / "clip-vit-large-patch14").mkdir(parents=True)

        # 创建必要的权重文件
        weight_file = model_base / "hunyuan-video-t2v-720p" / "transformers" / "mp_rank_00_model_states.pt"
        weight_file.touch()

        yield model_base


# ------------------------------ 适配器基础功能测试 ------------------------------
class TestHunyuanVideoModelAdapter:
    @staticmethod
    def test_initialization(adapter, temp_model_dir):
        """测试初始化"""
        assert adapter.model_type == "hunyuan_video"
        assert adapter.model_path == temp_model_dir

    @staticmethod
    def test_get_model_info(adapter):
        """测试模型信息获取"""
        assert adapter.get_model_type() == "hunyuan_video"
        assert adapter.get_model_pedigree() == "hunyuan_video"

    @staticmethod
    def test_handle_dataset(adapter):
        """测试数据集处理"""
        samples = [
            VlmCalibSample(text="prompt one"),
            VlmCalibSample(text="prompt two"),
        ]
        result = adapter.handle_dataset(samples)
        assert result == samples

    @staticmethod
    def test_handle_dataset_rejects_image(adapter):
        with pytest.raises(SchemaValidateError):
            adapter.handle_dataset([VlmCalibSample(text="hi", image="/tmp/a.png")])

    @staticmethod
    def test_enable_kv_cache(adapter):
        """测试KV缓存启用"""
        mock_model = Mock()
        adapter.enable_kv_cache(mock_model, True)
        # 方法应无异常执行
        assert True

    @staticmethod
    def test_init_model_returns_transformer(adapter):
        """测试模型初始化返回transformer"""
        mock_transformer = Mock()
        adapter.transformer = mock_transformer
        result = adapter.init_model()
        assert result == {'': mock_transformer}

    @pytest.fixture
    def adapter(self, temp_model_dir):
        """创建适配器实例"""
        with patch("msmodelslim.model.hunyuan_video.model_adapter.HunyuanVideoModelAdapter._check_import_dependency"):
            adapter_instance = HunyuanVideoModelAdapter("hunyuan_video", temp_model_dir)
        adapter_instance.model_args.model_base = str(temp_model_dir)
        return adapter_instance

# ------------------------------ 模型前向传播测试 ------------------------------
class TestModelForward:
    @staticmethod
    @pytest.mark.parametrize(
        "mock_inputs",  # 参数名
        [
            # 测试用例1：字典输入
            {"input_tensor": torch.randn(1, 10, 512)},
            # 测试用例2：元组输入
            (torch.randn(1, 10, 512), torch.randn(1, 10)),
        ],
        # 可选：为每个用例命名，方便识别测试结果
        ids=["dict_input", "tuple_input"]
    )
    def test_generate_model_forward_with_different_inputs(adapter_with_model, mock_inputs):
        """测试不同类型输入（字典/元组）的前向传播"""
        mock_model = adapter_with_model.transformer

        def mock_to_device_func(x, _):
            return x

        with patch('msmodelslim.model.hunyuan_video.model_adapter.to_device') as mock_to_device, \
                patch('msmodelslim.model.hunyuan_video.model_adapter.TransformersForwardBreak', Exception), \
                patch('msmodelslim.model.hunyuan_video.model_adapter.dist') as mock_dist:
            mock_to_device.side_effect = mock_to_device_func
            mock_dist.is_initialized.return_value = False

            generator = adapter_with_model.generate_model_forward(mock_model, mock_inputs)
            assert generator is not None

    @staticmethod
    def test_generate_model_visit(adapter_with_model):
        """测试模型遍历生成器"""
        mock_model = adapter_with_model.transformer

        # 使用patch来模拟generated_decoder_layer_visit_func_with_keyword
        with (patch(
                'msmodelslim.model.hunyuan_video.model_adapter.generated_decoder_layer_visit_func_with_keyword')
                as mock_visit_func):
            mock_generator = MagicMock()
            mock_visit_func.return_value = mock_generator

            generator = adapter_with_model.generate_model_visit(mock_model)

            # 验证返回的是正确的生成器
            assert generator == mock_generator
            # 验证函数被正确调用
            mock_visit_func.assert_called_once_with(mock_model, keyword="streamblock")

    @pytest.fixture
    def adapter_with_model(self, temp_model_dir):
        """创建带有正确模拟transformer模型的适配器"""
        with patch("msmodelslim.model.hunyuan_video.model_adapter.HunyuanVideoModelAdapter._check_import_dependency"):
            adapter = HunyuanVideoModelAdapter("hunyuan_video", temp_model_dir)

        # 创建真实的transformer模拟结构
        mock_transformer = MagicMock()

        # 创建包含"streamblock"的模拟模块
        mock_streamblock_1 = MagicMock()
        mock_streamblock_2 = MagicMock()

        type(mock_streamblock_1).__name__ = "StreamBlock"
        type(mock_streamblock_2).__name__ = "StreamBlock"

        # 设置模块的named_modules返回值
        mock_modules = [
            ('blocks.0', mock_streamblock_1),
            ('blocks.1', mock_streamblock_2),
            ('embedding', MagicMock()),
            ('norm', MagicMock()),
        ]

        mock_transformer.named_modules.return_value = mock_modules

        # 设置forward方法，确保会调用注册的hook
        def transformer_forward(*args, **kwargs):
            # 模拟调用第一个streamblock的前向传播
            # 这会触发注册的forward_pre_hook
            return mock_streamblock_1.forward(*args, **kwargs)

        mock_transformer.forward = transformer_forward
        mock_transformer.__call__ = transformer_forward

        # 设置适配器的transformer
        adapter.transformer = mock_transformer

        return adapter

# ------------------------------ Pipeline加载测试 ------------------------------
class TestLoadPipeline:
    @staticmethod
    def test_normal_execution(mock_self, mock_env):
        """测试正常执行流程"""
        # 模拟HunyuanVideoSampler.from_pretrained的返回值
        mock_sampler = MagicMock()
        mock_sampler.pipeline = MagicMock()
        mock_sampler.pipeline.transformer = MagicMock()

        from hyvideo.inference import HunyuanVideoSampler
        HunyuanVideoSampler.from_pretrained.return_value = mock_sampler

        HunyuanVideoModelAdapter._load_pipeline(mock_self)

        # 验证HunyuanVideoSampler被正确调用
        HunyuanVideoSampler.from_pretrained.assert_called_once()

        # 验证transformer被设置
        assert mock_self.transformer is not None
        assert mock_self.hunyuan_video_sampler is not None

    @staticmethod
    def test_unsupported_ulysses_degree(mock_self, mock_env):
        """测试不支持的ulysses_degree"""
        mock_self.model_args.ulysses_degree = 2
        with pytest.raises(UnsupportedError):
            HunyuanVideoModelAdapter._load_pipeline(mock_self)

    @staticmethod
    def test_unsupported_ring_degree(mock_self, mock_env):
        """测试不支持的ring_degree"""
        mock_self.model_args.ring_degree = 2
        with pytest.raises(UnsupportedError):
            HunyuanVideoModelAdapter._load_pipeline(mock_self)

    @staticmethod
    def test_unsupported_vae_parallel(mock_self, mock_env):
        """测试不支持的vae_parallel"""
        mock_self.model_args.vae_parallel = True
        with pytest.raises(UnsupportedError):
            HunyuanVideoModelAdapter._load_pipeline(mock_self)

    @staticmethod
    def test_init_model_loads_pipeline_and_cache(mock_self):
        """测试init_model绑定加载pipeline与cache"""
        mock_self._load_pipeline = Mock()
        mock_self._setup_cache = Mock()

        HunyuanVideoModelAdapter.init_model(mock_self)

        mock_self._load_pipeline.assert_called_once()
        mock_self._setup_cache.assert_called_once()

    @pytest.fixture
    def mock_self(self, temp_model_dir):
        """创建模拟的self对象"""
        mock = Mock()
        mock.model_args = Mock()
        mock.model_args.model_base = str(temp_model_dir)
        mock.model_args.ulysses_degree = 1
        mock.model_args.ring_degree = 1
        mock.model_args.vae_parallel = False
        mock._check_import_dependency = Mock()
        return mock

# ------------------------------ 参数验证测试 ------------------------------
class TestFinalizeRuntimeArgs:
    @staticmethod
    def test_invalid_model_base(mock_self, base_args):
        """测试无效的模型路径"""
        base_args.model_base = "/nonexistent/path"
        with patch('pathlib.Path.exists', return_value=False):
            with pytest.raises(SchemaValidateError):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

    @staticmethod
    def test_infer_steps_default(mock_self, base_args):
        """测试infer_steps默认值"""
        base_args.infer_steps = None
        with patch('pathlib.Path.exists', return_value=True):
            HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)
        assert base_args.infer_steps == 50

    @staticmethod
    def test_infer_steps_invalid_type(mock_self, base_args):
        """测试无效的infer_steps类型"""
        base_args.infer_steps = "50"
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(SchemaValidateError):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

    @staticmethod
    def test_infer_steps_negative(mock_self, base_args):
        """测试负的infer_steps"""
        base_args.infer_steps = -1
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(SchemaValidateError):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

    @staticmethod
    def test_batch_size_default(mock_self, base_args):
        """测试batch_size默认值"""
        base_args.batch_size = None
        with patch('pathlib.Path.exists', return_value=True):
            HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)
        assert base_args.batch_size == 1

    @staticmethod
    def test_batch_size_invalid_type(mock_self, base_args):
        """测试无效的batch_size类型"""
        base_args.batch_size = "1"
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(SchemaValidateError):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

    @staticmethod
    def test_batch_size_negative(mock_self, base_args):
        """测试负的batch_size"""
        base_args.batch_size = 0
        with patch('pathlib.Path.exists', return_value=True):
            with pytest.raises(SchemaValidateError):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

    @staticmethod
    def test_seed_default(mock_self, base_args):
        """测试seed默认值"""
        base_args.seed = None
        with patch('pathlib.Path.exists', return_value=True):
            HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)
        assert base_args.seed == 0  # 注意：代码中先设为0，然后如果是负数才随机

    @staticmethod
    def test_seed_negative_random(mock_self, base_args):
        """测试负seed时的随机生成"""
        with patch("msmodelslim.model.hunyuan_video.model_adapter.random.randint", return_value=999):
            base_args.seed = -5
            with patch('pathlib.Path.exists', return_value=True):
                HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)
            assert base_args.seed == 999

    @staticmethod
    def test_task_config_set_correctly(mock_self, base_args):
        """测试task_config参数被正确设置为'hunyuanvideo'"""
        with patch('pathlib.Path.exists', return_value=True):
            HunyuanVideoModelAdapter._finalize_runtime_args(mock_self, base_args)

        # 验证task_config被正确设置
        assert hasattr(base_args, 'task_config')
        assert base_args.task_config == TASK_CONFIG

    @pytest.fixture
    def mock_self(self):
        """创建模拟的self对象"""
        mock = Mock()
        mock._check_import_dependency = Mock()
        return mock

    @pytest.fixture
    def base_args(self, temp_model_dir):
        """基础参数fixture"""

        class Args:
            def __init__(self):
                self.model_base = str(temp_model_dir)
                self.save_path = "/tmp/results"
                self.save_path_suffix = ""
                self.infer_steps = 50
                self.batch_size = 1
                self.seed = 42
                self.prompt = "test prompt"

            def __contains__(self, item):
                return hasattr(self, item)

        return Args()


class TestInferenceConfig:
    @staticmethod
    def test_build_inference_config_rejects_unknown_key(adapter):
        with pytest.raises(SchemaValidateError):
            adapter.build_inference_config({"illegal_attr": 1})

    @staticmethod
    def test_build_inference_config_rejects_task(adapter):
        with pytest.raises(SchemaValidateError):
            adapter.build_inference_config({"task": "hunyuan_video"})


class TestConfigureRuntime:
    @staticmethod
    def test_configure_runtime_merges_yaml(adapter, temp_model_dir):
        _ = temp_model_dir
        inference_config = adapter.build_inference_config({"infer_steps": 60, "batch_size": 2})
        with patch.object(adapter, "_parse_args_from_hyvideo", side_effect=adapter._parse_args_from_hyvideo) as mock_parse:
            adapter.configure_runtime(inference_config)
            assert mock_parse.call_count >= 2
        assert adapter.inference_config.infer_steps == 60
        assert adapter.model_args.task_config == TASK_CONFIG

    @staticmethod
    def test_set_model_args_compat(adapter):
        adapter.set_model_args({"infer_steps": 55})
        assert adapter.inference_config.infer_steps == 55

# ------------------------------ 校准推理测试 ------------------------------
class TestInferenceDumpCalibData:
    @staticmethod
    def test_inference_dump_calib_data_success(mock_self):
        """测试校准 dump 推理成功执行"""
        inference_config = HunyuanVideoModelAdapter.HunyuanVideoInferenceConfig(
            video_size=(720, 1280),
            infer_steps=50,
            seed=42,
        )
        dataset = [VlmCalibSample(text="calib prompt")]
        with patch("msmodelslim.model.hunyuan_video.model_adapter.torch") as mock_torch, \
                patch("msmodelslim.model.hunyuan_video.model_adapter.tqdm") as mock_tqdm, \
                patch("msmodelslim.model.hunyuan_video.model_adapter.time") as mock_time:
            mock_tqdm.return_value.__iter__.return_value = dataset
            mock_time.time.side_effect = [1.0, 3.0]
            mock_stream = Mock()
            mock_torch.npu.Stream.return_value = mock_stream
            HunyuanVideoModelAdapter.inference_dump_calib_data(
                mock_self,
                dataset=dataset,
                inference_config=inference_config,
            )
        mock_self.hunyuan_video_sampler.predict.assert_called_once()
        _, kwargs = mock_self.hunyuan_video_sampler.predict.call_args
        assert kwargs["prompt"] == "calib prompt"

    @staticmethod
    def test_inference_dump_empty_dataset_raises(mock_self):
        inference_config = HunyuanVideoModelAdapter.HunyuanVideoInferenceConfig()
        with pytest.raises(SchemaValidateError):
            HunyuanVideoModelAdapter.inference_dump_calib_data(
                mock_self, dataset=[], inference_config=inference_config,
            )

    @pytest.fixture
    def mock_self(self):
        mock = Mock()
        mock.model_args = argparse.Namespace(
            video_size=(720, 1280),
            video_length=129,
            seed=42,
            neg_prompt=None,
            infer_steps=50,
            cfg_scale=1.0,
            num_videos=1,
            flow_shift=7.0,
            batch_size=1,
            embedded_cfg_scale=6.0,
        )
        mock.hunyuan_video_sampler = Mock()
        mock.hunyuan_video_sampler.predict = Mock(return_value=Mock())
        return mock

    @pytest.fixture(autouse=True)
    def mock_dependencies(self):
        """模拟依赖"""
        with patch('msmodelslim.model.hunyuan_video.model_adapter.torch') as mock_torch, \
                patch('msmodelslim.model.hunyuan_video.model_adapter.tqdm') as mock_tqdm, \
                patch('msmodelslim.model.hunyuan_video.model_adapter.time') as mock_time, \
                patch('msmodelslim.model.hunyuan_video.model_adapter.logging'):
            mock_tqdm.return_value.__iter__.return_value = [1]
            mock_time.time.side_effect = [1.0, 3.0]  # begin=1.0, end=3.0
            mock_stream = Mock()
            mock_torch.npu.Stream.return_value = mock_stream

            yield

# ------------------------------ 量化应用测试 ------------------------------
class TestQuantizationContext:
    @staticmethod
    def test_quantization_context_success(mock_self, process_func):
        """测试量化上下文成功"""

        class MockNoSync:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        mock_self.no_sync = Mock(return_value=MockNoSync())

        with HunyuanVideoModelAdapter.quantization_context(mock_self, None):
            process_func()

        mock_self.transformer.named_modules.assert_called_once()
        process_func.assert_called_once()

    @pytest.fixture
    def mock_self(self):
        """创建包含transformer结构的模拟self对象"""
        mock = Mock()

        # 创建模拟的transformer模块
        module_embedding = Mock()
        module_block = Mock()
        module_norm = Mock()

        transformer = Mock()
        transformer.named_modules.return_value = [
            ('embedding', module_embedding),
            ('blocks.0', module_block),
            ('norm', module_norm)
        ]
        mock.transformer = transformer

        return mock

    @pytest.fixture
    def process_func(self):
        """模拟的处理函数"""
        return Mock()

# ------------------------------ Cache设置测试 ------------------------------
class TestSetupCache:
    @staticmethod
    def test_setup_cache_basic(mock_self):
        """测试基础cache设置"""
        with patch('mindiesd.CacheConfig') as mock_cache_config, \
                patch('mindiesd.CacheAgent') as mock_cache_agent:
            # 确保CacheConfig可以被实例化
            mock_cache_config.return_value = MagicMock()
            mock_cache_agent.return_value = MagicMock()

            HunyuanVideoModelAdapter._setup_cache(mock_self)

            # 验证CacheConfig被调用
            assert mock_cache_config.call_count >= 2

    @staticmethod
    def test_setup_cache_with_attention_cache(mock_self):
        """测试启用attention cache"""
        mock_self.model_args.use_attentioncache = True
        mock_self.model_args.start_step = 9
        mock_self.model_args.attentioncache_interval = 3
        mock_self.model_args.end_step = 47

        with patch('mindiesd.CacheConfig') as mock_cache_config, \
                patch('mindiesd.CacheAgent') as mock_cache_agent:
            # 确保CacheConfig可以被实例化
            mock_cache_config.return_value = MagicMock()
            mock_cache_agent.return_value = MagicMock()

            HunyuanVideoModelAdapter._setup_cache(mock_self)

            # 验证CacheConfig被调用时包含attention cache参数
            call_args_list = mock_cache_config.call_args_list
            attention_cache_calls = [
                call
                for call in call_args_list
                if call[1].get('method') == 'attention_cache'
            ]
            assert len(attention_cache_calls) >= 2

    @pytest.fixture
    def mock_self(self):
        """创建模拟的self对象"""
        mock = Mock()
        mock.model_args = Mock()
        mock.model_args.use_cache = False
        mock.model_args.use_cache_double = False
        mock.model_args.use_attentioncache = False
        mock.model_args.infer_steps = 50

        # 模拟transformer结构
        mock.transformer = Mock()
        mock.transformer.single_blocks = [Mock() for _ in range(10)]
        mock.transformer.double_blocks = [Mock() for _ in range(10)]

        # 模拟mindiesd模块
        mock_mindiesd = Mock()
        mock_mindiesd.CacheConfig = Mock()
        mock_mindiesd.CacheAgent = Mock()

        # 使用patch.dict模拟sys.modules
        with patch.dict('sys.modules',
                        {'mindiesd': mock_mindiesd}):
            yield mock

# ------------------------------ 依赖检查测试 ------------------------------
class TestCheckImportDependency:
    @staticmethod
    def test_successful_import(mock_self):
        """测试依赖导入成功"""
        # 由于使用了fixture模拟，导入应该成功
        HunyuanVideoModelAdapter._check_import_dependency(mock_self)

    @staticmethod
    def test_import_failure(mock_self, monkeypatch):
        """测试依赖导入失败"""
        # 临时移除hyvideo模块
        original_hyvideo = sys.modules.get('hyvideo')
        if 'hyvideo' in sys.modules:
            monkeypatch.delitem(sys.modules, 'hyvideo')

        try:
            with pytest.raises(ImportError) as exc_info:
                HunyuanVideoModelAdapter._check_import_dependency(mock_self)
            assert "Failed to import required components from hunyuanvideo" in str(exc_info.value)
        finally:
            # 恢复模块
            if original_hyvideo is not None:
                sys.modules['hyvideo'] = original_hyvideo

    @pytest.fixture
    def mock_self(self):
        return Mock()


