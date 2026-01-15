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
from typing import List, Union, Optional, Tuple, Dict, Set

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
            List of VlmCalibSample: [VlmCalibSample(text="...", image="..."), ...]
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

            image_text_map = self._load_mixed_from_jsonl(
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
                        get_logger().warning(f"The image '{img_name}' exists in JSON but the text is empty, "
                                             f"using the default text: {self.default_text}")
                        sample = VlmCalibSample(text=self.default_text, image=str(img_path))
                else:
                    # 需求3：JSON无该图片 → 用默认文本+警告
                    get_logger().warning(f"The image '{img_name}' does not exist in JSON, "
                                         f"using the default text: {self.default_text}")
                    sample = VlmCalibSample(text=self.default_text, image=str(img_path))
                image_samples.append(sample)

            # 3.3 仅返回图片样本（无文本-only）
            get_logger().info(
                f"Completed loading from directory: a total of {len(image_samples)} image samples."
            )
            return image_samples

        else:
            # 3.4 无JSON：所有图片用default_text（无警告，因无JSON可匹配）
            get_logger().info(f"There are no JSON/JSONL files in the directory. "
                              f"All {len(image_files)} images use the default text: {self. default_text}")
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
    ) -> Dict[str, str]:
        """
        Load mixed dataset from JSONL file (Type 3 or 4).
        
        JSONL can contain:
        - Image+text: {"image": "img.jpg", "text": "What is this?"}
        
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
            Dict[str, str]: Mapping from image filename (e.g., "cat.jpg") to its corresponding text. 
                            Empty string if the entry has no "text" field or "text" is empty.
        """
        jsonl_path = get_valid_read_path(str(jsonl_path))

        image_abs_to_name = {img.absolute(): img.name for img in available_images}
        image_abs_paths: Set[Path] = set(image_abs_to_name.keys())
        image_text_map: Dict[str, str] = {}
        base_dir_abs = base_directory.absolute()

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
                        # 处理单个条目（仅图片条目）
                        self._process_json_item(
                            item=item,
                            hint=f"Line {line_num}",
                            image_abs_paths=image_abs_paths,
                            image_abs_to_name=image_abs_to_name,
                            image_text_map=image_text_map,
                            base_dir_abs=base_dir_abs
                        )

            # 处理JSON（整体解析）
            else:
                with open(jsonl_path, 'r', encoding='utf-8') as f:
                    try:
                        content = json.load(f)
                    except json.JSONDecodeError as e:
                        raise InvalidDatasetError(
                            f"Failed to parse JSON file: {jsonl_path}",
                            action=f"Ensure the file is valid JSON: {str(e)}"
                        ) from e
                # 统一转为列表处理（单个条目/列表条目）
                items = content if isinstance(content, list) else [content]
                for idx, item in enumerate(items, 1):
                    self._process_json_item(
                        item=item,
                        hint=f"Index {idx}" if isinstance(content, list) else "Root",
                        image_abs_paths=image_abs_paths,
                        image_abs_to_name=image_abs_to_name,
                        image_text_map=image_text_map,
                        base_dir_abs=base_dir_abs
                    )
        except Exception as e:
            raise InvalidDatasetError(
                f"Failed to parse JSON/JSONL file: {jsonl_path}",
                action=f"Check file accessibility and validity: {str(e)}"
            ) from e

        get_logger().info(
            f"JSON/JSONL parsing completed: {len(image_text_map)} valid image-text mappings (matched with directory images), all text-only entries ignored"
        )
        return image_text_map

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
        hint: str,  # 用于日志定位（如 "Line 5"、"Index 3"、"Root"）
        image_abs_paths: Set[Path],  # 目录中所有图片文件的绝对路径集合（用于校验图片是否存在）
        image_abs_to_name: Dict[Path, str],  # 图片绝对路径到文件名的映射（用于生成输出的文件名键）
        image_text_map: Dict[str, str],    # 输出参数：存储有效图片名到对应文本的映射（仅保留目录中存在的图片）
        base_dir_abs: Path  # 基础目录的绝对路径（用于将JSON条目中的相对图片路径解析为绝对路径）
    ) -> None:
        """
        功能描述：处理JSON/JSONL文件中的单个条目，验证并提取有效的图片-文本映射关系，忽略无效条目并记录警告日志。
        核心逻辑：
        1. 过滤纯字符串条目（文本-only，因流程以图片为核心，直接忽略）；
        2. 仅处理字典类型条目，且必须包含非空的"image"字段；
        3. 解析"image"字段中的路径（支持绝对/相对路径），校验路径是否存在、后缀是否为支持的图片格式；
        4. 仅保留目录中实际存在的图片，将其文件名与对应文本（无文本则存空字符串）写入输出映射；
        5. 对无效条目（如缺失image字段、路径不存在、后缀不支持等）累计计数并记录警告日志。

        Args:
            item: 单个JSON条目，类型仅支持字符串（str）或字典（dict）；
            hint: 日志定位标识，用于明确无效条目的位置（如JSONL的行号、JSON列表的索引）；
            image_abs_paths: 提前收集的目录内所有图片的绝对路径集合，用于快速校验图片是否存在；
            image_abs_to_name: 图片绝对路径与文件名的映射表，避免重复解析文件名；
            image_text_map: 输出用的字典，函数内部会直接修改该字典，添加有效图片的文本映射；
            base_dir_abs: 基础目录绝对路径，当JSON条目中的图片路径为相对路径时，基于此目录解析为绝对路径。

        Returns:
            None: 函数无返回值，通过修改输入参数`image_text_map`传递结果。

        Notes:
            - 函数会修改输入的`image_text_map`字典，无需额外返回；
            - 支持的图片后缀由类属性`self.supported_image_extensions`定义（默认：{'.jpg', '.jpeg', '.png'}）。
        """
        # 1. 处理纯字符串类型条目：属于文本-only，因当前流程以图片为核心，直接忽略并记录警告
        if isinstance(item, str):
            get_logger().warning(f"{hint}: Detected text-only entry (not image-related); skipped as the process is image-based")
            return

        # 2. 处理字典类型条目：仅保留包含有效"image"字段的条目
        if isinstance(item, dict):
            # 检查是否包含"image"字段，以及字段值是否非空（过滤空字符串/全空格）
            has_image_field = 'image' in item
            image_ref = item.get('image', '').strip()  # 提取"image"字段值并去除首尾空格

            # 2.1 无"image"字段或字段值为空：忽略该条目并记录警告
            if not has_image_field or not image_ref:
                get_logger().warning(f"{hint}: JSON entry has empty or missing 'image' field; skipped")
                return

            # 2.2 有有效"image"字段：执行路径解析、格式校验、存在性校验
            try:
                # 步骤1：将"image"字段值解析为Path对象（避免空字符串解析异常）
                json_img_path = Path(image_ref)

                # 步骤2：将路径转换为绝对路径（处理相对路径场景）
                if json_img_path.is_absolute():
                    json_img_abs = json_img_path.absolute()  # 已为绝对路径，直接转绝对路径对象
                else:
                    json_img_abs = (base_dir_abs / json_img_path).absolute()  # 相对路径：基于基础目录解析

                # 步骤3：校验图片后缀是否支持（过滤非图片文件，如.txt、.json等）
                if json_img_abs.suffix.lower() not in self.supported_image_extensions:
                    get_logger().warning(
                        f"{hint}: Image link '{image_ref}' (absolute path: {json_img_abs}) has unsupported suffix "
                        f"(only {self.supported_image_extensions} are allowed); entry discarded"
                    )
                    return

                # 步骤4：校验图片是否存在于当前目录的图片集合中
                if json_img_abs in image_abs_paths:
                    # 路径匹配：提取图片文件名，获取对应文本（无文本则存空字符串），写入输出映射
                    img_name = image_abs_to_name[json_img_abs]
                    json_text = item.get('text', '').strip()  # 提取"text"字段值，无则为空字符串
                    image_text_map[img_name] = json_text
                else:
                    # 路径不匹配/不存在
                    get_logger().warning(
                        f"{hint}: Image link '{image_ref}' (absolute path: {json_img_abs}) is not in the current directory; entry discarded"
                    )
                    return

            # 捕获路径解析过程中的异常（如非法路径字符、权限问题等）
            except Exception as e:
                get_logger().warning(
                    f"{hint}: Failed to parse image link '{image_ref}' - {str(e)}; entry discarded"
                )
                return

            # 字典条目处理完成，直接返回（避免进入后续无效类型分支）
            return

        # 3. 处理无效类型条目（既非字符串也非字典）：忽略并记录警告
        get_logger().warning(f"{hint}: Invalid entry type (requires dict with 'image' field); skipped")
        return
