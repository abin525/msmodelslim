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

import os
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union, Optional, Tuple, Dict

from msmodelslim.core.quant_service import DatasetLoaderInfra
from msmodelslim.utils.exception import InvalidDatasetError
from msmodelslim.utils.logging import get_logger, logger_setter
from msmodelslim.utils.security import get_valid_read_path


@dataclass
class VlmCalibSample:
    """Calibration sample for multimodal VLM."""
    text: str
    image: Optional[str] = None  # None for text-only


@logger_setter('msmodelslim.infra.vlm_dataset_loader')
class VLMDatasetLoader(DatasetLoaderInfra):
    """
    Dataset loader for multimodal vision-language models.
    
    Supports 4 types of calibration data:
    
    1. Pure text: Single json/jsonl file with text strings
       - Format: "Who are you?" or {"text": "Who are you?"}
       - Returns: [{"text": "...", "image": None}, ...]
    
    2. Pure images (default text): Image directory without json/jsonl
       - Uses default_text from config
       - Returns: [{"text": default_text, "image": "/path/to/img.jpg"}, ...]
    
    3. Pure images (custom text): Image directory + single json/jsonl
       - JSONL format: {"image": "img.jpg", "text": "What is this?"}
       - Returns: [{"text": "...", "image": "/path/to/img.jpg"}, ...]
    
    4. Mixed text and images: Directory with images + json/jsonl
       - JSONL can contain both text-only and image+text entries
       - Text-only: {"text": "Who are you?"} or just "Who are you?"
       - Image+text: {"image": "img.jpg", "text": "Describe this."}
       - Returns: mixed list of text-only and image+text samples
    
    Data structure:
        {
            'text': str,           # Text prompt/question (required)
            'image': Optional[str] # Image path (optional, None for text-only)
        }
    
    Like FileDatasetLoader, supports lab_calib short names:
        - "calibImages" -> searches in lab_calib/calibImages
        - "calib_data.jsonl" -> searches in lab_calib/calib_data.jsonl
    """
    
    def __init__(self, dataset_dir: Optional[Path] = None, default_text: str = "Describe this image in detail."):
        """
        Initialize dataset loader.
        
        Args:
            dataset_dir: Optional directory to search for relative paths (like lab_calib).
                        If None, will try to auto-detect lab_calib directory.
            default_text: Default text prompt for images without custom descriptions.
                         Defaults to "Describe this image in detail."
        """
        super().__init__()
        self.supported_image_extensions = {'.jpg', '.jpeg', '.png'}
        self.supported_data_extensions = {'.json', '.jsonl'}
        self.dataset_dir = dataset_dir
        self.default_text = default_text
    
    def get_dataset_by_name(self, dataset_name: str) -> List[VlmCalibSample]:
        """
        Load dataset by name or path.
        
        Supports 4 types:
        1. Pure text: json/jsonl file -> [{"text": "...", "image": None}, ...]
        2. Pure images (default text): image directory without json/jsonl
        3. Pure images (custom text): image directory + json/jsonl inside
        4. Mixed: directory with images + json/jsonl containing mixed entries
        
        Args:
            dataset_name: Can be:
                - Short name (e.g., "calibImages") -> searches in lab_calib/
                - Path to image directory (absolute or relative)
                - Path to json/jsonl file (absolute or relative)
                - Dataset identifier
        
        Returns:
            List of VlmCalibSample:
            - VlmCalibSample(text="Who are you?", image=None)               # text-only
            - VlmCalibSample(text="Describe this.", image="/path/img.jpg")  # image+text
        """
        dataset_path = Path(dataset_name)
        
        # Strategy (similar to FileDatasetLoader):
        # 1. If absolute path, use it directly
        # 2. If relative path exists, use it
        # 3. Otherwise, try to combine with dataset_dir (lab_calib)
        
        if dataset_path.is_absolute():
            # Case 1: Absolute path
            resolved_path = dataset_path
            get_logger().info(f"Using absolute path: {resolved_path}")
        elif dataset_path.exists():
            # Case 2: Relative path that exists from current directory
            resolved_path = dataset_path.resolve()
            get_logger().info(f"Using existing relative path: {dataset_name} -> {resolved_path}")
        else:
            # Case 3: Try to combine with dataset_dir (lab_calib)
            resolved_path = self.dataset_dir / dataset_name
            if os.path.exists(resolved_path):
                get_logger().info(f"Resolved short name: {dataset_name} -> {resolved_path}")
            else:
                # Path doesn't exist even after combining with dataset_dir
                action_hint = (
                    f"Please check if the path '{dataset_name}' is correct "
                    f"or if it exists in {self.dataset_dir}"
                )
                resolved_path = self._resolve_path_with_fallback(
                    dataset_name, dataset_path, action_hint
                )

        # Ensure path exists
        if not resolved_path.exists():
            get_logger().error(f"Dataset path not found: {resolved_path}")
            raise InvalidDatasetError(
                f"Dataset path does not exist: {resolved_path}",
                action=f"Please check if the path '{resolved_path}' is correct and exists"
            )

        # Dispatch based on type
        if resolved_path.is_dir():
            # Type 2, 3, or 4: Directory (images only, images+json/jsonl, or mixed)
            resolved_path = get_valid_read_path(str(resolved_path), is_dir=True, check_user_stat=True)
            get_logger().info(f"Loading from directory: {resolved_path}")
            return self._load_from_directory(resolved_path)
        elif resolved_path.is_file() and resolved_path.suffix.lower() in self.supported_data_extensions:
            # Type 1: Pure text json/jsonl file
            file_suffix = resolved_path.suffix.lower()
            resolved_path = get_valid_read_path(str(resolved_path), is_dir=False, check_user_stat=True)
            get_logger().info(f"Loading pure text dataset from {file_suffix} file: {resolved_path}")
            return self._load_text_from_file(resolved_path, file_suffix=file_suffix)
        else:
            # Unknown type or unsupported file format
            get_logger().error(f"Unsupported dataset type: {resolved_path}")
            raise InvalidDatasetError(
                f"Dataset path exists but is not a valid type: {resolved_path}",
                action="Please provide either a directory (images/mixed) or a json/jsonl file (text)"
            )

    def _resolve_path_with_fallback(
        self,
        dataset_name: str,
        dataset_path: Path,
        action_hint: str,
    ) -> Path:
        """
        Resolve a relative path; raise InvalidDatasetError with consistent logging and hint.
        """
        try:
            resolved_path = dataset_path.resolve()
            if resolved_path.exists():
                get_logger().info(f"Resolved relative path: {dataset_name} -> {resolved_path}")
                return resolved_path
            get_logger().error(f"Dataset path not found: {dataset_name}")
            raise InvalidDatasetError(
                f"Dataset path does not exist: {dataset_name}",
                action=action_hint,
            )
        except InvalidDatasetError:
            raise
        except Exception as e:
            get_logger().error(f"Failed to resolve path {dataset_name}: {e}")
            raise InvalidDatasetError(
                f"Failed to resolve dataset path: {dataset_name}",
                action="Please check if the path is valid and accessible",
            ) from e

    def _load_text_from_file(self, file_path: Union[Path, str], file_suffix: str = ".jsonl") -> List[VlmCalibSample]:
        """
        Load pure text dataset from json/jsonl file (Type 1).
        
        For .jsonl:
            Each line must be an independent JSON value:
            - Plain string: "Who are you?"
            - Dict with text: {"text": "Who are you?"}

        For .json:
            The entire file must be a single valid JSON value:
            - A list of strings or dicts (same formats as above)
            - Or a single string/dict
        
        Args:
            file_path: Path to json/jsonl file
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text="...", image=None), ...]
        """
        file_path = get_valid_read_path(str(file_path))
        dataset: List[VlmCalibSample] = []

        def _push_item(item, line_num_hint: str):
            if isinstance(item, str):
                dataset.append(VlmCalibSample(text=item, image=None))
                return True
            if isinstance(item, dict) and 'text' in item:
                dataset.append(VlmCalibSample(text=item['text'], image=None))
                return True
            get_logger().warning(
                f"{line_num_hint}: Invalid format (expected string or dict with 'text'), skipping"
            )
            return False

        if file_suffix == ".jsonl":
            # Line-by-line JSONL parsing
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        item = json.loads(line)
                        ok = _push_item(item, f"Line {line_num}")
                        if not ok:
                            continue
                    except json.JSONDecodeError as e:
                        get_logger().warning(f"Line {line_num}: Invalid JSON - {e}, skipping")
                        continue
                    except Exception as e:
                        get_logger().warning(f"Line {line_num}: Error - {e}, skipping")
                        continue
        else:
            # Whole-file JSON parsing for .json
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = json.load(f)
            except json.JSONDecodeError as e:
                raise InvalidDatasetError(
                    f"Failed to parse JSON file: {file_path}",
                    action=f"Ensure the file is a valid JSON value (list/string/dict): {e}"
                ) from e
            except Exception as e:
                raise InvalidDatasetError(
                    f"Failed to read JSON file: {file_path}",
                    action="Ensure the file is accessible and valid JSON"
                ) from e

            if isinstance(content, list):
                for idx, item in enumerate(content, 1):
                    ok = _push_item(item, f"Index {idx}")
                    if not ok:
                        continue
            else:
                ok = _push_item(content, "Root")
                if not ok:
                    get_logger().warning("Root: No valid text entry found in JSON root, skipping")

        if not dataset:
            raise InvalidDatasetError(
                f"No valid text entries found in file: {file_path}",
                action="Check json/jsonl format: use plain string or {\"text\": \"...\"}"
            )

        get_logger().info(f"Loaded {len(dataset)} pure text samples from {file_path}")
        return dataset
    
    def _load_from_directory(self, directory: Union[Path, str]) -> List[VlmCalibSample]:
        """
        Load dataset from directory (Type 2, 3, or 4).
        
        Logic:
        - If no json/jsonl: Type 2 (pure images with default text)
        - If has json/jsonl: Type 3 or 4 (images with custom text, or mixed)
        
        Args:
            directory: Path to directory
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text="...", image="..." or None), ...]
        """
        directory = Path(get_valid_read_path(str(directory), is_dir=True, check_user_stat=True))
        
        # Find images in directory
        image_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_image_extensions
        ]
        if not image_files:
            raise InvalidDatasetError(
                f"No images or data files found in directory: {directory}",
                action="Ensure directory contains images (.jpg/.jpeg/.png) or a json/jsonl file"
            )
        
        # Find json/jsonl files in directory
        data_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_data_extensions
        ]
        
        if len(data_files) > 1:
            get_logger().warning(
                f"Found multiple json/jsonl files in {directory}, using first one: {data_files[0].name}"
            )

        if data_files:
            # Type 3 or 4: Has json/jsonl file
            data_file = data_files[0]
            file_suffix = data_file.suffix.lower()
            get_logger().info(f"Found data file: {data_file.name}, loading mixed/image-text dataset")
            
            image_text_map, text_only_samples = self._load_mixed_from_jsonl(
                jsonl_path=data_file,
                base_directory=directory,
                available_images=image_files,
                file_suffix=file_suffix
            )

            # 3.2 遍历所有目录图片，生成图片样本（需求1-3）
            image_samples = []
            for img_path in sorted(image_files):
                img_name = img_path.name
                if img_name in image_text_map:
                    # 需求2：JSON有该图片 → 检查text是否为空
                    json_text = image_text_map[img_name]
                    if json_text:
                        sample = VlmCalibSample(text=json_text, image=str(img_path))
                    else:
                        get_logger().warning(f"图片'{img_name}'在JSON中存在但text为空，使用默认文本：{self.default_text}")
                        sample = VlmCalibSample(text=self.default_text, image=str(img_path))
                else:
                    # 需求3：JSON无该图片 → 用默认文本+警告
                    get_logger().warning(f"图片'{img_name}'在JSON中不存在，使用默认文本：{self.default_text}")
                    sample = VlmCalibSample(text=self.default_text, image=str(img_path))
                image_samples.append(sample)

            # 3.3 合并图片样本和文本-only样本
            combined_samples = image_samples + text_only_samples
            get_logger().info(
                f"从目录加载完成：{len(image_samples)}个图片样本（全部目录图片），"
                f"{len(text_only_samples)}个文本-only样本"
            )
            return combined_samples

        else:
            # 3.4 无JSON：所有图片用default_text（无警告，因无JSON可匹配）
            get_logger().info(f"目录中无JSON/JSONL文件，所有{len(image_files)}张图片使用默认文本：{self.default_text}")
            return self._load_images_with_default_text(image_files)
    
    def _load_images_with_default_text(self, image_files: List[Path]) -> List[VlmCalibSample]:
        """
        Load images with default text prompt (Type 2).
        
        Args:
            image_files: List of image file paths
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text=default_text, image="/path/to/img.jpg"), ...]
        """
        get_logger().info(f"Loading {len(image_files)} images with default text: '{self.default_text}'")
        
        return [
            VlmCalibSample(text=self.default_text, image=str(img_path))
            for img_path in sorted(image_files)
        ]
    
    def _load_mixed_from_jsonl(
        self, 
        jsonl_path: Union[Path, str], 
        base_directory: Path,
        available_images: List[Path],
        file_suffix: str = ".jsonl"
    ) -> Tuple[Dict[str, str], List[VlmCalibSample]]:
        """
        Load mixed dataset from JSONL file (Type 3 or 4).
        
        JSONL can contain:
        - Image+text: {"image": "img.jpg", "text": "What is this?"}
        - Text-only: {"text": "Who are you?"} or just "Who are you?"
        
        For Type 3 (pure images with custom text):
        - All entries must have 'image' field
        - Image count must match available images
        
        For Type 4 (mixed):
        - Can have both image+text and text-only entries
        - Image entries must reference existing images
        
        Args:
            jsonl_path: Path to JSONL file
            base_directory: Base directory for resolving relative image paths
            available_images: List of available image files in directory
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text="...", image="..." or None), ...]
        """
        jsonl_path = get_valid_read_path(str(jsonl_path))
        image_filenames = {img.name: img for img in available_images}  # 目录图片映射
        image_text_map: Dict[str, str] = {}  # 输出：图片→文本映射
        text_only_samples: List[VlmCalibSample] = []  # 输出：文本-only样本
        self._json_discarded_count = 0  # 重置计数器

        try:
            # 处理JSONL（逐行解析）
            if file_suffix == ".jsonl":
                with open(jsonl_path, 'r', encoding='utf-8') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError as e:
                            get_logger().warning(f"Line {line_num}: JSON格式错误 - {e}，跳过")
                            continue
                        # 处理单个条目
                        self._process_json_item(
                            item=item,
                            hint=f"Line {line_num}",
                            image_filenames=image_filenames,
                            image_text_map=image_text_map,
                            text_only_samples=text_only_samples
                        )

            # 处理JSON（整体解析）
            else:
                with open(jsonl_path, 'r', encoding='utf-8') as f:
                    content = json.load(f)
                # 统一转为列表处理（单个条目/列表条目）
                items = content if isinstance(content, list) else [content]
                for idx, item in enumerate(items, 1):
                    self._process_json_item(
                        item=item,
                        hint=f"Index {idx}" if isinstance(content, list) else "Root",
                        image_filenames=image_filenames,
                        image_text_map=image_text_map,
                        text_only_samples=text_only_samples
                    )

        except Exception as e:
            raise InvalidDatasetError(
                f"解析JSON/JSONL文件失败：{jsonl_path}",
                action=f"检查文件可访问性和格式：{str(e)}"
            ) from e

        # 日志：JSON处理结果
        get_logger().info(
            f"解析JSON/JSONL完成：{len(image_text_map)}个图片文本映射（匹配目录图片），"
            f"{len(text_only_samples)}个文本-only样本，{self._json_discarded_count}个图片条目（目录不存在，已舍弃）"
        )
        return image_text_map, text_only_samples

    def _resolve_image_path(
        self,
        image_ref: str,
        base_directory: Path,
        image_filenames: Dict[str, Path],
        hint: str
    ) -> Optional[str]:
        """
        Resolve and validate image path for mixed json/jsonl entries.
        Returns validated path (str) or None if invalid.
        """
        image_path = Path(image_ref)
        if not image_path.is_absolute():
            if image_path.name in image_filenames:
                resolved_image = image_filenames[image_path.name]
            else:
                resolved_image = base_directory / image_ref
                if not resolved_image.exists():
                    get_logger().warning(f"{hint}: Image '{image_ref}' not found in directory, skipping")
                    return None
        else:
            resolved_image = image_path
            if not resolved_image.exists():
                get_logger().warning(f"{hint}: Image path '{image_ref}' does not exist, skipping")
                return None

        try:
            return get_valid_read_path(str(resolved_image))
        except Exception as e:
            get_logger().warning(f"{hint}: Failed to validate image path '{resolved_image}': {e}, skipping")
            return None

    def _process_json_item(
        self,
        item: Union[str, dict],
        hint: str,  # 用于日志定位（如Line 5、Index 3）
        image_filenames: Dict[str, Path],  # 目录图片：{文件名: 路径}
        image_text_map: Dict[str, str],    # 输出：图片名→文本映射
        text_only_samples: List[VlmCalibSample]  # 输出：文本-only样本
    ) -> None:
        """
        处理单个JSON条目：
        - 文本-only条目：加入text_only_samples
        - 图片-文本条目：仅保留目录存在的图片，加入image_text_map
        - 无效条目：跳过并告警
        """
        # 1. 纯字符串 → 文本-only
        if isinstance(item, str):
            text = item.strip()
            if text:
                text_only_samples.append(VlmCalibSample(text=text, image=None))
            else:
                get_logger().warning(f"{hint}: 文本-only条目为空字符串，跳过")
            return

        # 2. 字典 → 区分文本-only/图片-文本
        if isinstance(item, dict):
            has_image = 'image' in item
            has_text = 'text' in item

            # 2.1 文本-only（无image，有text）
            if not has_image and has_text:
                text = item['text'].strip()
                if text:
                    text_only_samples.append(VlmCalibSample(text=text, image=None))
                else:
                    get_logger().warning(f"{hint}: 文本-only条目text字段为空，跳过")
                return

            # 2.2 图片-文本（有image，需求4：目录不存在则舍弃）
            if has_image:
                image_ref = item['image']  # JSON中的图片引用（可能是路径或文件名）
                img_name = Path(image_ref).name  # 提取文件名，统一匹配目录图片

                # 目录无此图片 → 舍弃并告警
                if img_name not in image_filenames:
                    self._json_discarded_count += 1
                    get_logger().warning(f"{hint}: JSON中图片'{image_ref}'（文件名：{img_name}）在目录中不存在，舍弃该条目")
                    return

                # 目录有此图片 → 记录文本（可能为空，后续处理）
                json_text = item.get('text', '').strip()
                image_text_map[img_name] = json_text
                return

            # 2.3 既无image也无text → 跳过
            get_logger().warning(f"{hint}: 字典条目缺少'image'和'text'字段，跳过")
            return

        # 3. 无效类型（非字符串/字典）→ 跳过
        get_logger().warning(f"{hint}: 条目类型无效（需字符串或字典），跳过")
        return