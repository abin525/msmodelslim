#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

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

"""
Unit tests for VLMDatasetLoader chain-of-responsibility routing.

专注测试：
- _resolve_dataset_path 路径解析逻辑
- VLMDatasetLoader 路由到正确的 loader (JsonlDatasetLoader, IndexedDirectoryDatasetLoader, LegacyDirectoryDatasetLoader)
- 各 loader 的 is_support 判断逻辑
- 端到端集成场景
"""

import json
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest

from msmodelslim.infra.dataset_loader import (
    VLMDatasetLoader,
    VlmCalibSample,
)
from msmodelslim.infra.dataset_loader.vlm_dataset_loader import _resolve_dataset_path
from msmodelslim.utils.exception import InvalidDatasetError


@pytest.fixture(autouse=True)
def mock_security_checks():
    """Mock all security checks across the package."""
    def _fake(path: str, *_, **__) -> str:
        return path

    with patch(
        "msmodelslim.infra.dataset_loader.vlm_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ), patch(
        "msmodelslim.infra.dataset_loader.jsonl_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ), patch(
        "msmodelslim.infra.dataset_loader.indexed_directory_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ), patch(
        "msmodelslim.infra.dataset_loader.legacy_directory_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ):
        yield


def _write_jsonl(path: Path, lines: List[object]) -> None:
    """Write JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for item in lines:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _write_json(path: Path, data: object) -> None:
    """Write JSON file."""
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)


class TestResolveDatasetPath:
    """Test _resolve_dataset_path utility function."""

    def test_absolute_path_returns_directly(self, tmp_path: Path):
        """绝对路径直接返回。"""
        abs_path = tmp_path / "data.json"
        abs_path.write_text("{}", encoding="utf-8")
        
        result = _resolve_dataset_path(str(abs_path), None)
        assert result == abs_path

    def test_relative_path_resolves_from_cwd(self, tmp_path: Path, monkeypatch):
        """相对路径从当前目录解析。"""
        rel_file = tmp_path / "rel.json"
        rel_file.write_text("{}", encoding="utf-8")
        
        monkeypatch.chdir(tmp_path)
        result = _resolve_dataset_path("rel.json", None)
        
        assert result.exists()
        assert result.name == "rel.json"

    def test_dataset_dir_with_short_name(self, tmp_path: Path):
        """dataset_dir + short name 组合。"""
        dataset_dir = tmp_path / "lab_calib"
        dataset_dir.mkdir()
        
        data_dir = dataset_dir / "calibData"
        data_dir.mkdir()
        
        result = _resolve_dataset_path("calibData", dataset_dir)
        assert result == data_dir

    def test_fallback_to_resolve_when_dataset_dir_fails(self, tmp_path: Path, monkeypatch):
        """dataset_dir 失败后 fallback 到 resolve()。"""
        data_file = tmp_path / "fallback.json"
        data_file.write_text("{}", encoding="utf-8")
        
        monkeypatch.chdir(tmp_path)
        fake_dataset_dir = tmp_path / "nonexist"
        
        result = _resolve_dataset_path("fallback.json", fake_dataset_dir)
        assert result.exists()

    def test_path_not_exists_raises_error(self):
        """路径不存在时报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_dataset_path("nonexist.json", None)
        
        assert "does not exist" in str(exc_info.value)

    def test_all_candidates_fail_raises_detailed_error(self, tmp_path: Path):
        """所有候选路径失败时给出详细错误。"""
        dataset_dir = tmp_path / "lab_calib"
        dataset_dir.mkdir()
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_dataset_path("missing.json", dataset_dir)
        
        error_msg = str(exc_info.value)
        assert "none exists" in error_msg
        assert "dataset_dir" in error_msg


class TestVLMDatasetLoaderRouting:
    """Test VLMDatasetLoader chain-of-responsibility routing."""

    def test_routes_to_jsonl_loader_for_index_jsonl_file(self, tmp_path: Path):
        """路由到 JsonlDatasetLoader 处理 index.jsonl 文件。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "test"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(index_jsonl))
        
        assert len(dataset) == 1
        assert dataset[0].text == "test"

    def test_routes_to_jsonl_loader_for_index_json_file(self, tmp_path: Path):
        """路由到 JsonlDatasetLoader 处理 index.json 文件。"""
        index_json = tmp_path / "index.json"
        _write_json(index_json, [{"text": "json test"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(index_json))
        
        assert len(dataset) == 1
        assert dataset[0].text == "json test"

    def test_routes_to_indexed_dir_loader_for_dir_with_index_jsonl(self, tmp_path: Path):
        """路由到 IndexedDirectoryDatasetLoader 处理含 index.jsonl 的目录。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "indexed dir"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert len(dataset) == 1
        assert dataset[0].text == "indexed dir"

    def test_routes_to_indexed_dir_loader_for_dir_with_index_json(self, tmp_path: Path):
        """路由到 IndexedDirectoryDatasetLoader 处理含 index.json 的目录。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_json = dir_path / "index.json"
        _write_json(index_json, [{"text": "indexed json"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert len(dataset) == 1
        assert dataset[0].text == "indexed json"

    def test_routes_to_legacy_loader_for_image_directory(self, tmp_path: Path):
        """路由到 LegacyDirectoryDatasetLoader 处理纯图片目录。"""
        dir_path = tmp_path / "images"
        dir_path.mkdir()
        (dir_path / "img.jpg").write_bytes(b"img")
        
        loader = VLMDatasetLoader(default_text="LEGACY")
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert len(dataset) == 1
        assert dataset[0].text == "LEGACY"
        assert dataset[0].image is not None

    def test_routes_to_legacy_loader_for_non_index_json_file(self, tmp_path: Path):
        """路由到 LegacyDirectoryDatasetLoader 处理非 index 的 JSON 文件。"""
        json_file = tmp_path / "data.json"
        _write_json(json_file, [{"text": "legacy json"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(json_file))
        
        assert len(dataset) == 1
        assert dataset[0].text == "legacy json"

    def test_routes_to_legacy_loader_for_non_index_jsonl_file(self, tmp_path: Path):
        """路由到 LegacyDirectoryDatasetLoader 处理非 index 的 JSONL 文件。"""
        jsonl_file = tmp_path / "calib.jsonl"
        _write_jsonl(jsonl_file, [{"text": "legacy jsonl"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(jsonl_file))
        
        assert len(dataset) == 1
        assert dataset[0].text == "legacy jsonl"

    def test_unsupported_file_type_raises_error(self, tmp_path: Path):
        """不支持的文件类型报错。"""
        txt_file = tmp_path / "data.txt"
        txt_file.write_text("text", encoding="utf-8")
        
        loader = VLMDatasetLoader()
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.get_dataset_by_name(str(txt_file))
        
        assert "Unsupported dataset type" in str(exc_info.value)

    def test_short_name_resolution_with_dataset_dir(self, tmp_path: Path):
        """短名称通过 dataset_dir 解析。"""
        dataset_dir = tmp_path / "lab_calib"
        dataset_dir.mkdir()
        
        calib_dir = dataset_dir / "calibData"
        calib_dir.mkdir()
        (calib_dir / "img.jpg").write_bytes(b"img")
        
        loader = VLMDatasetLoader(dataset_dir=dataset_dir, default_text="SHORT")
        dataset = loader.get_dataset_by_name("calibData")
        
        assert len(dataset) == 1
        assert dataset[0].text == "SHORT"

    def test_default_text_propagated_to_loaders(self, tmp_path: Path):
        """default_text 正确传递给各 loader。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "img.jpg").write_bytes(b"img")
        
        loader = VLMDatasetLoader(default_text="CUSTOM_DEFAULT")
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert dataset[0].text == "CUSTOM_DEFAULT"


class TestLoaderChainPriority:
    """Test loader chain priority (JsonlLoader > IndexedDirLoader > LegacyLoader)."""

    def test_index_jsonl_file_takes_priority_over_legacy(self, tmp_path: Path):
        """index.jsonl 文件优先于 legacy loader。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "strict index"}])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(index_jsonl))
        
        # Should use strict JsonlDatasetLoader (text field required)
        assert len(dataset) == 1

    def test_directory_with_index_takes_priority_over_legacy(self, tmp_path: Path):
        """含 index 的目录优先于 legacy loader。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        # Both index and images present
        (dir_path / "img.jpg").write_bytes(b"img")
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "indexed"}])
        
        loader = VLMDatasetLoader(default_text="LEGACY_FALLBACK")
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        # Should use IndexedDirectoryDatasetLoader, not legacy
        assert len(dataset) == 1
        assert dataset[0].text == "indexed"


class TestEndToEndScenarios:
    """Test end-to-end integration scenarios."""

    def test_audio_dataset_with_index_jsonl(self, tmp_path: Path):
        """音频数据集通过 index.jsonl 加载。"""
        audio_file = tmp_path / "audio.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "audio sample", "audio": "audio.wav"},
        ])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(index_jsonl))
        
        assert len(dataset) == 1
        assert dataset[0].audio is not None
        assert "audio.wav" in dataset[0].audio

    def test_video_dataset_with_index_json_in_directory(self, tmp_path: Path):
        """视频数据集通过目录中的 index.json 加载。"""
        dir_path = tmp_path / "videos"
        dir_path.mkdir()
        
        video_file = dir_path / "video.mp4"
        video_file.write_bytes(b"video")
        
        index_json = dir_path / "index.json"
        _write_json(index_json, [
            {"text": "video sample", "video": "video.mp4"},
        ])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert len(dataset) == 1
        assert dataset[0].video is not None

    def test_mixed_modalities_in_indexed_directory(self, tmp_path: Path):
        """混合模态数据集。"""
        dir_path = tmp_path / "mixed"
        dir_path.mkdir()
        
        (dir_path / "img.jpg").write_bytes(b"img")
        (dir_path / "audio.wav").write_bytes(b"audio")
        (dir_path / "video.mp4").write_bytes(b"video")
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "text only"},
            {"text": "with image", "image": "img.jpg"},
            {"text": "with audio", "audio": "audio.wav"},
            {"text": "with video", "video": "video.mp4"},
        ])
        
        loader = VLMDatasetLoader()
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        assert len(dataset) == 4
        assert dataset[0].image is None
        assert dataset[1].image is not None
        assert dataset[2].audio is not None
        assert dataset[3].video is not None

    def test_legacy_text_plus_images_directory(self, tmp_path: Path):
        """Legacy 模式：文本 + 图片混合目录。"""
        dir_path = tmp_path / "legacy"
        dir_path.mkdir()
        
        (dir_path / "img1.jpg").write_bytes(b"1")
        (dir_path / "img2.jpg").write_bytes(b"2")
        
        data_jsonl = dir_path / "data.jsonl"
        _write_jsonl(data_jsonl, [
            {"text": "text only"},
            {"image": "img1.jpg", "text": "custom text"},
        ])
        
        loader = VLMDatasetLoader(default_text="DEFAULT")
        dataset = loader.get_dataset_by_name(str(dir_path))
        
        # text-only + img1 (custom) + img2 (default)
        assert len(dataset) == 3
        
        text_only = [s for s in dataset if s.image is None]
        assert len(text_only) == 1
        
        img2_samples = [s for s in dataset if s.image and "img2" in s.image]
        assert len(img2_samples) == 1
        assert img2_samples[0].text == "DEFAULT"


class TestErrorHandling:
    """Test error handling and edge cases."""

    def test_path_not_exists_raises_error(self, tmp_path: Path):
        """路径不存在时报错。"""
        loader = VLMDatasetLoader()
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.get_dataset_by_name(str(tmp_path / "nonexist"))
        
        assert "does not exist" in str(exc_info.value)

    def test_empty_loader_chain_raises_error(self, tmp_path: Path):
        """所有 loader 都不支持时报错。"""
        # Create an unsupported type (symlink, special file, etc.)
        txt_file = tmp_path / "data.txt"
        txt_file.write_text("unsupported", encoding="utf-8")
        
        loader = VLMDatasetLoader()
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.get_dataset_by_name(str(txt_file))
        
        assert "Unsupported" in str(exc_info.value)


class TestVlmCalibSample:
    """Test VlmCalibSample data class."""

    def test_sample_with_text_only(self):
        """仅文本样本。"""
        sample = VlmCalibSample(text="test")
        
        assert sample.text == "test"
        assert sample.image is None
        assert sample.audio is None
        assert sample.video is None

    def test_sample_with_all_modalities(self):
        """所有模态样本。"""
        sample = VlmCalibSample(
            text="test",
            image="/path/to/img.jpg",
            audio="/path/to/audio.wav",
            video="/path/to/video.mp4",
        )
        
        assert sample.text == "test"
        assert sample.image == "/path/to/img.jpg"
        assert sample.audio == "/path/to/audio.wav"
        assert sample.video == "/path/to/video.mp4"
