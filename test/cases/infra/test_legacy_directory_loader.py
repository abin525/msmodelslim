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
Detailed unit tests for LegacyDirectoryDatasetLoader.

目标：覆盖 legacy loader 的所有内部方法和边界条件，达到90%+行覆盖率。
"""

import json
from pathlib import Path
from typing import List
from unittest.mock import patch, MagicMock

import pytest

from msmodelslim.infra.dataset_loader import VlmCalibSample
from msmodelslim.infra.dataset_loader.legacy_directory_dataset_loader import (
    LegacyDirectoryDatasetLoader,
)
from msmodelslim.utils.exception import InvalidDatasetError


@pytest.fixture(autouse=True)
def mock_security():
    """Mock security checks."""
    def _fake(path: str, *_, **__) -> str:
        return path
    
    with patch(
        "msmodelslim.infra.dataset_loader.legacy_directory_dataset_loader.get_valid_read_path",
        side_effect=_fake,
    ):
        yield


def _write_jsonl(path: Path, lines: List[object]) -> None:
    """Write JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for item in lines:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


class TestGetTextWithWarning:
    """Test _get_text_with_warning method."""

    def test_valid_text_returned(self, tmp_path: Path):
        """有效文本正常返回。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": "  valid text  "}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result == "valid text"  # stripped

    def test_missing_text_with_default_returns_default(self, tmp_path: Path):
        """缺少 text 字段时返回 default_value。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"image": "test.jpg"}
        result = loader._get_text_with_warning(item, "Test", "DEFAULT")
        
        assert result == "DEFAULT"

    def test_missing_text_with_none_default_returns_none(self, tmp_path: Path):
        """缺少 text 且 default_value=None 时返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"image": "test.jpg"}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result is None

    def test_text_is_none_with_default_returns_default(self, tmp_path: Path):
        """text 为 None 时返回 default_value。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": None}
        result = loader._get_text_with_warning(item, "Test", "DEFAULT")
        
        assert result == "DEFAULT"

    def test_text_is_none_with_none_default_returns_none(self, tmp_path: Path):
        """text 为 None 且 default_value=None 时返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": None}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result is None

    def test_text_non_string_converted(self, tmp_path: Path):
        """非字符串 text 转换为字符串。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": 123}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result == "123"

    def test_text_conversion_fails_with_default(self, tmp_path: Path):
        """text 转换失败时返回 default。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        # Mock object that raises on str()
        bad_obj = MagicMock()
        bad_obj.__str__ = MagicMock(side_effect=RuntimeError("cannot convert"))
        
        item = {"text": bad_obj}
        result = loader._get_text_with_warning(item, "Test", "DEFAULT")
        
        assert result == "DEFAULT"

    def test_text_conversion_fails_with_none_default(self, tmp_path: Path):
        """text 转换失败且 default=None 时返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        bad_obj = MagicMock()
        bad_obj.__str__ = MagicMock(side_effect=RuntimeError("cannot convert"))
        
        item = {"text": bad_obj}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result is None

    def test_empty_string_with_default_returns_default(self, tmp_path: Path):
        """空字符串时返回 default。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": ""}
        result = loader._get_text_with_warning(item, "Test", "DEFAULT")
        
        assert result == "DEFAULT"

    def test_whitespace_only_with_default_returns_default(self, tmp_path: Path):
        """纯空白字符时返回 default。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": "   \n\t  "}
        result = loader._get_text_with_warning(item, "Test", "DEFAULT")
        
        assert result == "DEFAULT"

    def test_whitespace_only_with_none_default_returns_none(self, tmp_path: Path):
        """纯空白且 default=None 时返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        item = {"text": "   "}
        result = loader._get_text_with_warning(item, "Test", None)
        
        assert result is None


class TestHandlePlainString:
    """Test _handle_plain_string method."""

    def test_valid_string_returns_sample(self, tmp_path: Path):
        """有效字符串返回样本。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._handle_plain_string("  hello  ", "Test")
        
        assert isinstance(sample, VlmCalibSample)
        assert sample.text == "hello"
        assert is_img == 0
        assert is_txt == 1

    def test_empty_string_returns_none(self, tmp_path: Path):
        """空字符串返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._handle_plain_string("", "Test")
        
        assert sample is None
        assert is_img == 0
        assert is_txt == 0

    def test_whitespace_only_returns_none(self, tmp_path: Path):
        """纯空白返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._handle_plain_string("   \t\n  ", "Test")
        
        assert sample is None


class TestResolveImagePath:
    """Test _resolve_image_path method."""

    def test_valid_relative_image_in_filenames(self, tmp_path: Path):
        """有效的相对路径（在 filenames 中）。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        base_dir = tmp_path
        img = base_dir / "test.jpg"
        img.write_bytes(b"img")
        image_filenames = {img.name: img}
        
        result = loader._resolve_image_path("test.jpg", base_dir, image_filenames, "Test")
        
        assert result is not None
        assert "test.jpg" in result

    def test_valid_relative_image_resolved_from_base_dir(self, tmp_path: Path):
        """相对路径从 base_dir 解析。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        base_dir = tmp_path
        img = base_dir / "test.jpg"
        img.write_bytes(b"img")
        image_filenames = {img.name: img}
        
        result = loader._resolve_image_path("test.jpg", base_dir, image_filenames, "Test")
        
        assert result is not None

    def test_empty_image_ref_returns_none(self, tmp_path: Path):
        """空 image ref 返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        result = loader._resolve_image_path("", tmp_path, {}, "Test")
        
        assert result is None

    def test_none_image_ref_returns_none(self, tmp_path: Path):
        """None image ref 返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        result = loader._resolve_image_path(None, tmp_path, {}, "Test")
        
        assert result is None

    def test_non_string_image_ref_returns_none(self, tmp_path: Path):
        """非字符串 image ref 返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        result = loader._resolve_image_path(123, tmp_path, {}, "Test")
        
        assert result is None

    def test_invalid_path_construction_returns_none(self, tmp_path: Path):
        """Path 构造异常返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        # Mock Path to raise exception
        with patch('msmodelslim.infra.dataset_loader.legacy_directory_dataset_loader.Path', 
                   side_effect=RuntimeError("bad path")):
            result = loader._resolve_image_path("test.jpg", tmp_path, {}, "Test")
            
            assert result is None

    def test_unsupported_suffix_returns_none(self, tmp_path: Path):
        """不支持的后缀返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        result = loader._resolve_image_path("test.txt", tmp_path, {}, "Test")
        
        assert result is None

    def test_image_not_in_directory_returns_none(self, tmp_path: Path):
        """图片不在目录中返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        base_dir = tmp_path
        other_dir = tmp_path / "other"
        other_dir.mkdir()
        img = other_dir / "test.jpg"
        img.write_bytes(b"img")
        
        # Empty filenames map
        result = loader._resolve_image_path(str(img), base_dir, {}, "Test")
        
        assert result is None

    def test_absolute_path_not_exists_returns_none(self, tmp_path: Path):
        """绝对路径不存在返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        abs_path = tmp_path / "missing.jpg"
        result = loader._resolve_image_path(str(abs_path), tmp_path, {}, "Test")
        
        assert result is None


class TestLoadTextFromFile:
    """Test _load_text_from_file edge cases."""

    def test_json_with_list_content(self, tmp_path: Path):
        """JSON 文件包含列表。"""
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps([
            "string item",
            {"text": "dict item"},
            {"invalid": "skipped"},
        ]), encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(json_file, "default")
        
        assert len(dataset) == 2

    def test_json_with_single_string(self, tmp_path: Path):
        """JSON 文件包含单个字符串。"""
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps("single string"), encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(json_file, "default")
        
        assert len(dataset) == 1
        assert dataset[0].text == "single string"

    def test_json_with_single_dict(self, tmp_path: Path):
        """JSON 文件包含单个字典。"""
        json_file = tmp_path / "data.json"
        json_file.write_text(json.dumps({"text": "single dict"}), encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(json_file, "default")
        
        assert len(dataset) == 1
        assert dataset[0].text == "single dict"

    def test_json_parse_error_raises_exception(self, tmp_path: Path):
        """JSON 解析错误抛异常。"""
        json_file = tmp_path / "bad.json"
        json_file.write_text("{ bad json", encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(json_file, "default")
        
        assert "parse" in str(exc_info.value).lower()

    def test_json_read_error_raises_exception(self, tmp_path: Path):
        """JSON 读取错误抛异常。"""
        json_file = tmp_path / "data.json"
        json_file.write_text("{}", encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        with patch("builtins.open", side_effect=IOError("cannot read")):
            with pytest.raises(InvalidDatasetError) as exc_info:
                loader.load_data(json_file, "default")
            
            assert "read" in str(exc_info.value).lower()

    def test_jsonl_invalid_lines_skipped(self, tmp_path: Path):
        """JSONL 无效行被跳过。"""
        jsonl_file = tmp_path / "data.jsonl"
        with jsonl_file.open("w", encoding="utf-8") as f:
            f.write('{"text": "valid"}\n')
            f.write('{ bad json\n')
            f.write('{"text": "another valid"}\n')
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(jsonl_file, "default")
        
        # Only 2 valid lines
        assert len(dataset) == 2

    def test_jsonl_empty_lines_skipped(self, tmp_path: Path):
        """JSONL 空行被跳过。"""
        jsonl_file = tmp_path / "data.jsonl"
        with jsonl_file.open("w", encoding="utf-8") as f:
            f.write('{"text": "first"}\n')
            f.write('\n')
            f.write('   \n')
            f.write('{"text": "second"}\n')
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(jsonl_file, "default")
        
        assert len(dataset) == 2


class TestLoadFromDirectory:
    """Test _load_from_directory edge cases."""

    def test_multiple_jsonl_files_raises_error(self, tmp_path: Path):
        """多个 json/jsonl 文件时报错（与 legacy 行为一致）。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        (dir_path / "img.jpg").write_bytes(b"img")
        
        # Create multiple files
        file1 = dir_path / "a.jsonl"
        _write_jsonl(file1, [{"text": "from a"}])
        
        file2 = dir_path / "b.jsonl"
        _write_jsonl(file2, [{"text": "from b"}])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(dir_path, "default")
        assert "multiple json/jsonl files" in str(exc_info.value)


class TestLoadMixedFromJsonl:
    """Test _load_mixed_from_jsonl detailed scenarios."""

    def test_image_count_mismatch_warning(self, tmp_path: Path):
        """图片数量不匹配时记录 warning。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img1 = dir_path / "img1.jpg"
        img1.write_bytes(b"1")
        img2 = dir_path / "img2.jpg"
        img2.write_bytes(b"2")
        
        jsonl_file = dir_path / "data.jsonl"
        _write_jsonl(jsonl_file, [
            {"image": "img1.jpg", "text": "only one image"},
        ])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        # Should have 2 entries (1 from jsonl + 1 appended with default)
        assert len(dataset) == 2

    def test_json_file_with_root_object(self, tmp_path: Path):
        """JSON 文件根为单个对象。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img = dir_path / "img.jpg"
        img.write_bytes(b"img")
        
        json_file = dir_path / "data.json"
        json_file.write_text(json.dumps({"image": "img.jpg", "text": "root object"}), 
                             encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        assert len(dataset) == 1
        assert dataset[0].text == "root object"

    def test_all_invalid_entries_raises_error(self, tmp_path: Path):
        """所有条目无效时报错。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        # No images
        jsonl_file = dir_path / "data.jsonl"
        _write_jsonl(jsonl_file, [
            {"invalid": "field"},
        ])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(dir_path, "default")
        
        # Legacy loader checks images in directory first.
        assert "No images files found in directory" in str(exc_info.value)


class TestParseJsonlLine:
    """Test _parse_jsonl_line edge cases."""

    def test_plain_string_line(self, tmp_path: Path):
        """纯字符串行。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line(
            '"hello"', 1, tmp_path, {}
        )
        
        assert sample.text == "hello"
        assert is_img == 0
        assert is_txt == 1

    def test_empty_line_returns_none(self, tmp_path: Path):
        """空行返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line("", 1, tmp_path, {})
        
        assert sample is None

    def test_whitespace_line_returns_none(self, tmp_path: Path):
        """空白行返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line("   ", 1, tmp_path, {})
        
        assert sample is None

    def test_invalid_json_returns_none(self, tmp_path: Path):
        """无效 JSON 返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line("{ bad", 1, tmp_path, {})
        
        assert sample is None

    def test_dict_with_only_image(self, tmp_path: Path):
        """字典仅包含 image 字段。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "DEFAULT_TEXT")
        
        base_dir = tmp_path
        img = base_dir / "test.jpg"
        img.write_bytes(b"img")
        image_filenames = {img.name: img}
        
        sample, is_img, is_txt = loader._parse_jsonl_line(
            '{"image": "test.jpg"}', 1, base_dir, image_filenames
        )
        
        assert sample.text == "DEFAULT_TEXT"  # Uses default
        assert is_img == 1
        assert is_txt == 0

    def test_dict_with_only_text(self, tmp_path: Path):
        """字典仅包含 text 字段。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line(
            '{"text": "only text"}', 1, tmp_path, {}
        )
        
        assert sample.text == "only text"
        assert is_img == 0
        assert is_txt == 1

    def test_dict_missing_both_fields_returns_none(self, tmp_path: Path):
        """字典缺少 image 和 text 返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line(
            '{"foo": "bar"}', 1, tmp_path, {}
        )
        
        assert sample is None

    def test_non_dict_non_string_returns_none(self, tmp_path: Path):
        """非字典非字符串返回 None。"""
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        sample, is_img, is_txt = loader._parse_jsonl_line(
            '[1, 2, 3]', 1, tmp_path, {}
        )
        
        assert sample is None


class TestComplexScenarios:
    """Test complex real-world scenarios."""

    def test_directory_with_json_file_mixed_content(self, tmp_path: Path):
        """目录 + JSON 文件，混合内容。"""
        dir_path = tmp_path / "mixed"
        dir_path.mkdir()
        
        # Create images
        for i in range(5):
            (dir_path / f"img{i}.jpg").write_bytes(b"img")
        
        # JSON references some images and has text-only entries
        json_file = dir_path / "data.json"
        json_file.write_text(json.dumps([
            {"text": "pure text 1"},
            {"image": "img0.jpg", "text": "custom for img0"},
            {"text": "pure text 2"},
            {"image": "img1.jpg"},  # Uses default text
            # img2, img3, img4 not referenced
        ]), encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "DEFAULT")
        dataset = loader.load_data(dir_path, "DEFAULT")
        
        # 2 text + 4 images (2 from json + 3 appended)
        assert len(dataset) == 7
        
        text_only = [s for s in dataset if s.image is None]
        assert len(text_only) == 2
        
        images_with_default = [s for s in dataset if s.image and s.text == "DEFAULT"]
        assert len(images_with_default) == 4  # img1, img2, img3, img4

    def test_jsonl_with_various_text_edge_cases(self, tmp_path: Path):
        """JSONL 各种文本边界情况。"""
        jsonl_file = tmp_path / "edge.jsonl"
        with jsonl_file.open("w", encoding="utf-8") as f:
            f.write('{"text": "  spaces  "}\n')  # Should strip
            f.write('{"text": ""}\n')  # Empty string - skipped
            f.write('{"text": null}\n')  # null - skipped
            f.write('{"text": 123}\n')  # Number - converted
            f.write('"plain string"\n')  # Plain string
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(jsonl_file, "default")
        
        # Valid: spaces (stripped), 123 (converted), plain string = 3
        assert len(dataset) == 3
        texts = [s.text for s in dataset]
        assert "spaces" in texts
        assert "123" in texts
        assert "plain string" in texts

    def test_image_path_whitespace_stripped(self, tmp_path: Path):
        """图片路径的空白被 strip。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img = dir_path / "img.jpg"
        img.write_bytes(b"img")
        
        jsonl_file = dir_path / "data.jsonl"
        _write_jsonl(jsonl_file, [
            {"image": "  img.jpg  ", "text": "test"},
        ])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        assert len(dataset) >= 1
        img_samples = [s for s in dataset if s.image and "img.jpg" in s.image]
        assert len(img_samples) == 1

    def test_case_insensitive_suffix_matching(self, tmp_path: Path):
        """后缀匹配不区分大小写。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        (dir_path / "IMG.JPG").write_bytes(b"img")
        (dir_path / "photo.PNG").write_bytes(b"img")
        (dir_path / "pic.JpEg").write_bytes(b"img")
        
        loader = LegacyDirectoryDatasetLoader({".jpg", ".jpeg", ".png"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        assert len(dataset) == 3


class TestProcessedImagesTracking:
    """Test processed_images tracking in mixed loading."""

    def test_processed_images_not_duplicated(self, tmp_path: Path):
        """已处理的图片不重复。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img = dir_path / "img.jpg"
        img.write_bytes(b"img")
        
        jsonl_file = dir_path / "data.jsonl"
        _write_jsonl(jsonl_file, [
            {"image": "img.jpg", "text": "custom"},
        ])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        # Should have exactly 1 entry (from jsonl), not duplicated with default
        assert len(dataset) == 1
        assert dataset[0].text == "custom"


class TestTypeDispatch:
    """Test type dispatch logic in load_data."""

    def test_dispatch_to_directory_loading(self, tmp_path: Path):
        """分发到目录加载。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "img.jpg").write_bytes(b"img")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(dir_path, "default")
        
        assert len(dataset) == 1

    def test_dispatch_to_file_loading(self, tmp_path: Path):
        """分发到文件加载。"""
        jsonl_file = tmp_path / "data.jsonl"
        _write_jsonl(jsonl_file, [{"text": "test"}])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        dataset = loader.load_data(jsonl_file, "default")
        
        assert len(dataset) == 1

    def test_unsupported_path_type_raises_error(self, tmp_path: Path):
        """不支持的路径类型报错。"""
        txt_file = tmp_path / "data.txt"
        txt_file.write_text("text", encoding="utf-8")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "default")
        
        with pytest.raises(InvalidDatasetError) as exc_info:
            loader.load_data(txt_file, "default")
        
        assert "not a valid type" in str(exc_info.value)


class TestDefaultTextPropagation:
    """Test default_text parameter propagation."""

    def test_default_text_updated_in_load_data(self, tmp_path: Path):
        """load_data 更新 default_text。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        (dir_path / "img.jpg").write_bytes(b"img")
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "INITIAL")
        
        # Call with different default_text
        dataset = loader.load_data(dir_path, "UPDATED")
        
        assert dataset[0].text == "UPDATED"

    def test_default_text_used_for_unreferenced_images(self, tmp_path: Path):
        """未引用图片使用 default_text。"""
        dir_path = tmp_path / "data"
        dir_path.mkdir()
        
        img1 = dir_path / "img1.jpg"
        img1.write_bytes(b"1")
        img2 = dir_path / "img2.jpg"
        img2.write_bytes(b"2")
        
        jsonl_file = dir_path / "data.jsonl"
        _write_jsonl(jsonl_file, [
            {"image": "img1.jpg", "text": "custom"},
        ])
        
        loader = LegacyDirectoryDatasetLoader({".jpg"}, "FALLBACK")
        dataset = loader.load_data(dir_path, "FALLBACK")
        
        img2_sample = [s for s in dataset if s.image and "img2" in s.image][0]
        assert img2_sample.text == "FALLBACK"
