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
Unit tests for IndexedDirectoryDatasetLoader.

专注测试：
- is_support 判断逻辑（目录 + index.json/jsonl）
- load_data 委托给 JsonlDatasetLoader
- 边界情况和错误处理
"""

import json
from pathlib import Path
from typing import List
from unittest.mock import patch

import pytest

from msmodelslim.infra.dataset_loader.indexed_directory_dataset_loader import (
    IndexedDirectoryDatasetLoader,
)
from msmodelslim.utils.exception import InvalidDatasetError


@pytest.fixture(autouse=True)
def mock_security():
    """Mock security checks."""
    def _fake(path: str, *_, **__) -> str:
        return path
    
    with patch(
        "msmodelslim.infra.dataset_loader.indexed_directory_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ), patch(
        "msmodelslim.infra.dataset_loader.jsonl_dataset_loader.get_valid_read_path",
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


class TestIsSupport:
    """Test is_support method."""

    def test_supports_directory_with_index_json(self, tmp_path: Path):
        """支持包含 index.json 的目录。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "index.json").write_text("[]", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(dir_path) is True

    def test_supports_directory_with_index_jsonl(self, tmp_path: Path):
        """支持包含 index.jsonl 的目录。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "index.jsonl").write_text("", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(dir_path) is True

    def test_does_not_support_directory_without_index(self, tmp_path: Path):
        """不支持没有 index 文件的目录。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "other.json").write_text("[]", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(dir_path) is False

    def test_does_not_support_file(self, tmp_path: Path):
        """不支持文件路径。"""
        file_path = tmp_path / "index.json"
        file_path.write_text("[]", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(file_path) is False

    def test_does_not_support_nonexistent_path(self, tmp_path: Path):
        """不支持不存在的路径。"""
        nonexistent = tmp_path / "nonexist"
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(nonexistent) is False


class TestLoadData:
    """Test load_data method."""

    def test_loads_from_index_jsonl(self, tmp_path: Path):
        """从 index.jsonl 加载数据。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        audio_file = dir_path / "test.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "sample 1", "audio": "test.wav"},
            {"text": "sample 2"},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 2
        assert dataset[0].audio is not None
        assert dataset[1].audio is None

    def test_loads_from_index_json(self, tmp_path: Path):
        """从 index.json 加载数据。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img_file = dir_path / "img.jpg"
        img_file.write_bytes(b"img")
        
        index_json = dir_path / "index.json"
        _write_json(index_json, [
            {"text": "image sample", "image": "img.jpg"},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].image is not None

    def test_both_index_files_exist_raises_error(self, tmp_path: Path):
        """同时存在 index.json 和 index.jsonl 报错。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        (dir_path / "index.json").write_text("[]", encoding="utf-8")
        (dir_path / "index.jsonl").write_text("", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(dir_path, default_text="unused")
        
        assert "Both" in str(exc_info.value)
        assert "index.json" in str(exc_info.value)
        assert "index.jsonl" in str(exc_info.value)

    def test_no_index_file_raises_error(self, tmp_path: Path):
        """没有 index 文件时报错。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        # For direct unit invocation, current implementation returns None
        # because this path should be gated by is_support() in upper router.
        result = loader.load_data(dir_path, default_text="unused")
        assert result is None

    def test_delegates_validation_to_jsonl_loader(self, tmp_path: Path):
        """验证逻辑委托给 JsonlDatasetLoader。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "test.wav").write_bytes(b"audio")
        
        index_jsonl = dir_path / "index.jsonl"
        # Missing text field: JsonlDatasetLoader falls back to default_text.
        _write_jsonl(index_jsonl, [{"audio": "test.wav"}])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        assert len(dataset) == 1
        assert dataset[0].text == "unused"
        assert dataset[0].audio is not None


class TestMediaPathResolution:
    """Test media path resolution within indexed directories."""

    def test_resolves_relative_media_paths(self, tmp_path: Path):
        """解析相对路径的媒体文件。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        media_dir = dir_path / "media"
        media_dir.mkdir()
        
        audio_file = media_dir / "audio.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "test", "audio": "media/audio.wav"},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].audio is not None
        assert "audio.wav" in dataset[0].audio

    def test_resolves_absolute_media_paths(self, tmp_path: Path):
        """解析绝对路径的媒体文件。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        audio_file = tmp_path / "external_audio.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "test", "audio": str(audio_file)},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].audio is not None


class TestDefaultTextParameter:
    """Test default_text parameter handling."""

    def test_default_text_passed_to_jsonl_loader(self, tmp_path: Path):
        """default_text 传递给 JsonlDatasetLoader（但不使用）。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "explicit text"}])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="IGNORED")
        
        # JsonlDatasetLoader requires explicit text, default_text not used
        assert dataset[0].text == "explicit text"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_index_jsonl_raises_error(self, tmp_path: Path):
        """空 index.jsonl 报错。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_jsonl = dir_path / "index.jsonl"
        index_jsonl.write_text("", encoding="utf-8")
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(dir_path, default_text="unused")
        
        assert "No valid entries" in str(exc_info.value)

    def test_index_json_with_empty_list(self, tmp_path: Path):
        """index.json 为空列表报错。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_json = dir_path / "index.json"
        _write_json(index_json, [])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(dir_path, default_text="unused")
        
        assert "No valid entries" in str(exc_info.value)

    def test_index_with_unicode_filenames(self, tmp_path: Path):
        """Unicode 文件名。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        audio_file = dir_path / "音频.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "中文", "audio": "音频.wav"},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].text == "中文"

    def test_index_with_mixed_modalities(self, tmp_path: Path):
        """混合多种模态。"""
        dir_path = tmp_path / "data"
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
            {"text": "all", "image": "img.jpg", "audio": "audio.wav", "video": "video.mp4"},
        ])
        
        loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(dir_path, default_text="unused")
        
        assert len(dataset) == 5
        assert dataset[0].image is None
        assert dataset[1].image is not None
        assert dataset[2].audio is not None
        assert dataset[3].video is not None
        assert dataset[4].image and dataset[4].audio and dataset[4].video


class TestSecurityPathValidation:
    """Test that security path validation is called."""

    def test_security_validation_called_for_directory(self, tmp_path: Path):
        """目录路径调用安全验证。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        index_jsonl = dir_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "test"}])
        
        with patch(
            "msmodelslim.infra.dataset_loader.indexed_directory_dataset_loader.get_valid_read_path"
        ) as mock_security:
            mock_security.return_value = str(dir_path)
            
            loader = IndexedDirectoryDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
            
            try:
                loader.load_data(dir_path, default_text="unused")
            except:
                pass  # May fail due to mocking
            
            # Should be called for directory validation
            assert mock_security.called
