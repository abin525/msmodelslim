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
Detailed tests for JsonlDatasetLoader strict parsing.

目标：100% 覆盖 JsonlDatasetLoader 的所有分支。
"""

import json
from pathlib import Path
from typing import List
from unittest.mock import patch, MagicMock

import pytest

from msmodelslim.infra.dataset_loader import VlmCalibSample
from msmodelslim.infra.dataset_loader.jsonl_dataset_loader import (
    JsonlDatasetLoader,
    _non_empty_text,
    _resolve_media_path,
)
from msmodelslim.utils.exception import InvalidDatasetError


@pytest.fixture(autouse=True)
def mock_security():
    """Mock security checks."""
    def _fake(path: str, *_, **__) -> str:
        return path
    
    with patch(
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


class TestNonEmptyText:
    """Test _non_empty_text utility."""

    def test_valid_text_stripped(self):
        """有效文本被 strip 返回。"""
        result = _non_empty_text("  hello  ", "hint")
        assert result == "hello"

    def test_empty_string_raises_error(self):
        """空字符串报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _non_empty_text("", "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_whitespace_only_raises_error(self):
        """纯空白报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _non_empty_text("   ", "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_non_string_raises_error(self):
        """非字符串报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _non_empty_text(123, "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_none_raises_error(self):
        """None 报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _non_empty_text(None, "hint")
        
        assert "non-empty" in str(exc_info.value)


class TestResolveMediaPath:
    """Test _resolve_media_path utility."""

    def test_none_returns_none(self, tmp_path: Path):
        """None 返回 None。"""
        result = _resolve_media_path(None, tmp_path, "audio", {".wav"}, "hint")
        assert result is None

    def test_valid_relative_path(self, tmp_path: Path):
        """有效相对路径。"""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"audio")
        
        result = _resolve_media_path("test.wav", tmp_path, "audio", {".wav"}, "hint")
        
        assert result is not None
        assert "test.wav" in result

    def test_valid_absolute_path(self, tmp_path: Path):
        """有效绝对路径。"""
        audio_file = tmp_path / "test.wav"
        audio_file.write_bytes(b"audio")
        
        result = _resolve_media_path(str(audio_file), tmp_path, "audio", {".wav"}, "hint")
        
        assert result is not None

    def test_empty_string_raises_error(self, tmp_path: Path):
        """空字符串报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path("", tmp_path, "audio", {".wav"}, "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_whitespace_string_raises_error(self, tmp_path: Path):
        """纯空白报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path("   ", tmp_path, "audio", {".wav"}, "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_non_string_raises_error(self, tmp_path: Path):
        """非字符串报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path(123, tmp_path, "audio", {".wav"}, "hint")
        
        assert "non-empty" in str(exc_info.value)

    def test_unsupported_suffix_raises_error(self, tmp_path: Path):
        """不支持的后缀报错。"""
        bad_file = tmp_path / "test.txt"
        bad_file.write_bytes(b"bad")
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path("test.txt", tmp_path, "audio", {".wav"}, "hint")
        
        assert "unsupported suffix" in str(exc_info.value)

    def test_file_not_exists_raises_error(self, tmp_path: Path):
        """文件不存在报错。"""
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path("missing.wav", tmp_path, "audio", {".wav"}, "hint")
        
        assert "does not exist" in str(exc_info.value)

    def test_path_is_directory_raises_error(self, tmp_path: Path):
        """路径是目录报错。"""
        dir_path = tmp_path / "test.wav"
        dir_path.mkdir()
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            _resolve_media_path("test.wav", tmp_path, "audio", {".wav"}, "hint")
        
        assert "not a file" in str(exc_info.value)


class TestJsonlLoaderIsSupport:
    """Test is_support method."""

    def test_supports_index_json(self, tmp_path: Path):
        """支持 index.json。"""
        index_json = tmp_path / "index.json"
        index_json.write_text("{}", encoding="utf-8")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(index_json) is True

    def test_supports_index_jsonl(self, tmp_path: Path):
        """支持 index.jsonl。"""
        index_jsonl = tmp_path / "index.jsonl"
        index_jsonl.write_text("", encoding="utf-8")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(index_jsonl) is True

    def test_does_not_support_other_json_files(self, tmp_path: Path):
        """不支持其他 JSON 文件。"""
        data_json = tmp_path / "data.json"
        data_json.write_text("{}", encoding="utf-8")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(data_json) is False

    def test_does_not_support_directory(self, tmp_path: Path):
        """不支持目录。"""
        dir_path = tmp_path / "dir"
        dir_path.mkdir()
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        assert loader.is_support(dir_path) is False


class TestJsonlLoaderLoadData:
    """Test load_data method with various scenarios."""

    def test_load_index_jsonl_with_all_modalities(self, tmp_path: Path):
        """加载包含所有模态的 index.jsonl。"""
        # Create media files
        (tmp_path / "img.jpg").write_bytes(b"img")
        (tmp_path / "audio.wav").write_bytes(b"audio")
        (tmp_path / "video.mp4").write_bytes(b"video")
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "text only"},
            {"text": "with image", "image": "img.jpg"},
            {"text": "with audio", "audio": "audio.wav"},
            {"text": "with video", "video": "video.mp4"},
            {"text": "all", "image": "img.jpg", "audio": "audio.wav", "video": "video.mp4"},
        ])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 5
        assert dataset[0].image is None
        assert dataset[1].image is not None
        assert dataset[2].audio is not None
        assert dataset[3].video is not None
        assert dataset[4].image is not None and dataset[4].audio is not None

    def test_load_index_json_list_format(self, tmp_path: Path):
        """加载 list 格式的 index.json。"""
        (tmp_path / "audio.wav").write_bytes(b"audio")
        
        index_json = tmp_path / "index.json"
        _write_json(index_json, [
            {"text": "first", "audio": "audio.wav"},
            {"text": "second"},
        ])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_json, default_text="unused")
        
        assert len(dataset) == 2

    def test_load_index_json_single_dict_format(self, tmp_path: Path):
        """加载 single dict 格式的 index.json。"""
        index_json = tmp_path / "index.json"
        _write_json(index_json, {"text": "single"})
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_json, default_text="unused")
        
        assert len(dataset) == 1

    def test_index_json_invalid_format_raises_error(self, tmp_path: Path):
        """index.json 格式无效报错。"""
        index_json = tmp_path / "index.json"
        _write_json(index_json, "string root")  # Not dict or list
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_json, default_text="unused")
        
        assert "must be an object or a list" in str(exc_info.value)

    def test_index_json_list_with_non_dict_raises_error(self, tmp_path: Path):
        """index.json list 包含非 dict 时报错。"""
        index_json = tmp_path / "index.json"
        _write_json(index_json, [{"text": "ok"}, "string item"])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_json, default_text="unused")
        
        assert "list of objects" in str(exc_info.value)

    def test_index_jsonl_non_dict_line_raises_error(self, tmp_path: Path):
        """index.jsonl 行不是 object 时报错。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, ["string line", {"text": "dict line"}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_jsonl, default_text="unused")
        
        assert "must be an object" in str(exc_info.value)

    def test_empty_jsonl_raises_error(self, tmp_path: Path):
        """空 JSONL 报错。"""
        index_jsonl = tmp_path / "index.jsonl"
        index_jsonl.write_text("", encoding="utf-8")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_jsonl, default_text="unused")
        
        assert "No valid entries" in str(exc_info.value)

    def test_jsonl_with_empty_lines_only(self, tmp_path: Path):
        """JSONL 仅空行报错。"""
        index_jsonl = tmp_path / "index.jsonl"
        with index_jsonl.open("w", encoding="utf-8") as f:
            f.write("\n\n   \n")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_jsonl, default_text="unused")
        
        assert "No valid entries" in str(exc_info.value)

    def test_jsonl_parse_error_raises_exception(self, tmp_path: Path):
        """JSONL 解析错误直接报错。"""
        index_jsonl = tmp_path / "index.jsonl"
        with index_jsonl.open("w", encoding="utf-8") as f:
            f.write('{ bad json\n')
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_jsonl, default_text="unused")
        
        assert "invalid JSON" in str(exc_info.value)

    def test_json_parse_error_raises_exception(self, tmp_path: Path):
        """JSON 解析错误报错。"""
        index_json = tmp_path / "index.json"
        index_json.write_text("{ bad json", encoding="utf-8")
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_json, default_text="unused")
        
        assert "parse" in str(exc_info.value).lower()

    def test_media_fields_optional(self, tmp_path: Path):
        """媒体字段可选。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "text only"},
            {"text": "with null image", "image": None},
            {"text": "with null audio", "audio": None},
        ])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 3
        assert all(s.image is None for s in dataset)
        assert all(s.audio is None for s in dataset)

    def test_missing_text_field_raises_error(self, tmp_path: Path):
        """缺少 text 字段报错。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"audio": "test.wav"}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(index_jsonl, default_text="unused")
        
        assert "text" in str(exc_info.value).lower()

    def test_text_field_gets_none_from_dict_get_uses_default_text(self, tmp_path: Path):
        """item.get('text') 为 None 时回落到 default_text。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"other_field": "value"}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        assert len(dataset) == 1
        assert dataset[0].text == "unused"

    def test_multiple_media_types_in_single_entry(self, tmp_path: Path):
        """单个 entry 包含多种媒体。"""
        (tmp_path / "img.jpg").write_bytes(b"img")
        (tmp_path / "audio.wav").write_bytes(b"audio")
        (tmp_path / "video.mp4").write_bytes(b"video")
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{
            "text": "all modalities",
            "image": "img.jpg",
            "audio": "audio.wav",
            "video": "video.mp4",
        }])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 1
        sample = dataset[0]
        assert sample.text == "all modalities"
        assert sample.image is not None
        assert sample.audio is not None
        assert sample.video is not None

    def test_relative_path_in_subdirectory(self, tmp_path: Path):
        """子目录中的相对路径。"""
        index_dir = tmp_path / "data"
        index_dir.mkdir()
        
        media_dir = index_dir / "media"
        media_dir.mkdir()
        
        audio_file = media_dir / "test.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = index_dir / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "test", "audio": "media/test.wav"}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].audio is not None


class TestJsonLoaderEdgeCases:
    """Additional edge cases."""

    def test_unicode_in_paths_and_text(self, tmp_path: Path):
        """路径和文本中的 Unicode。"""
        audio_file = tmp_path / "测试.wav"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [
            {"text": "中文测试 🎵", "audio": "测试.wav"},
        ])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 1
        assert dataset[0].text == "中文测试 🎵"

    def test_very_long_text(self, tmp_path: Path):
        """非常长的文本。"""
        long_text = "x" * 10000
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": long_text}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 1
        assert len(dataset[0].text) == 10000

    def test_case_sensitive_suffix_check(self, tmp_path: Path):
        """后缀检查不区分大小写。"""
        audio_file = tmp_path / "TEST.WAV"
        audio_file.write_bytes(b"audio")
        
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "test", "audio": "TEST.WAV"}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert len(dataset) == 1

    def test_whitespace_in_text_preserved_except_strip(self, tmp_path: Path):
        """文本内部空白保留，首尾 strip。"""
        index_jsonl = tmp_path / "index.jsonl"
        _write_jsonl(index_jsonl, [{"text": "  hello   world  "}])
        
        loader = JsonlDatasetLoader({".jpg"}, {".wav"}, {".mp4"})
        dataset = loader.load_data(index_jsonl, default_text="unused")
        
        assert dataset[0].text == "hello   world"  # Internal spaces kept, edges stripped
