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
    audio: Optional[str] = None  # None for text-only
    video: Optional[str] = None  # None for text-only


@logger_setter('msmodelslim.infra.vlm_dataset_loader')
class VLMDatasetLoader(DatasetLoaderInfra):
    """
    Dataset loader for multimodal vision-language models.
    
    Currently supports 7 types of calibration data:
    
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
    
    5. Pure audio: Audio directory without json/jsonl
       - Uses default_text from config
       - Returns: [{"text": default_text, "audio": "/path/to/audio.wav"}, ...]
    
    6. Pure video: Video directory without json/jsonl
       - Uses default_text from config
       - Returns: [{"text": default_text, "video": "/path/to/video.mp4"}, ...]
    
    7. Multimodal mixed (text/image/audio/video): Directory with images/audios/videos + json/jsonl
       - JSONL can contain any combination of text, image, audio, video
       - Text-only: {"text": "Who are you?"} or just "Who are you?"
       - All modalities: {"image": "img.jpg", "audio": "audio.wav", "video": "video.mp4", "text": "..."}
       - Returns: [{"text": default_text, "video": "/path/to/video.mp4", "audio": "/path/to/audio.wav", "image": "/path/to/img.jpg"}, ...]
    
    Data structure:
        {
            'text': str,           # Text prompt/question (required)
            'image': Optional[str] # Image path (optional, None for text-only)
            'audio': Optional[str] # Audio path (optional, None for text-only)
            'video': Optional[str] # Video path (optional, None for text-only)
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
        self.supported_audio_extensions = {'.wav', '.mp3'}
        self.supported_video_extensions = {'.mp4'}
        self.supported_data_extensions = {'.json', '.jsonl'}
        self.dataset_dir = dataset_dir
        self.default_text = default_text
    
    def get_dataset_by_name(self, dataset_name: str) -> List[VlmCalibSample]:
        """
        Load dataset by name or path.
        
        Supports 7 types:
        1. Pure text: json/jsonl file -> [{"text": "...", "image": None}, ...]
        2. Pure images (default text): image directory without json/jsonl
        3. Pure images (custom text): image directory + json/jsonl inside
        4. Mixed: directory with images + json/jsonl containing mixed entries
        5. Pure audio: audio directory without json/jsonl
        6. Pure video: video directory without json/jsonl
        7. Multimodal mixed: directory with images/audios/videos + json/jsonl containing any combination
        
        Args:
            dataset_name: Can be:
                - Short name (e.g., "calibImages") -> searches in lab_calib/
                - Path to image directory (absolute or relative)
                - Path to json/jsonl file (absolute or relative)
                - Dataset identifier
        
        Returns:
            List of VlmCalibSample:
            - VlmCalibSample(text="Who are you?", image=None, audio=None, video=None)  # text-only
            - VlmCalibSample(text="Describe this.", image="/path/img.jpg", audio=None, video=None)  # image+text
            - VlmCalibSample(text="Describe this.", audio="/path/audio.wav", image=None, video=None)  # audio+text
            - VlmCalibSample(text="Describe this.", video="/path/video.mp4", image=None, audio=None)  # video+text
            - VlmCalibSample(text="Describe this.", image="/path/img.jpg", audio="/path/audio.wav", video="/path/video.mp4")  # all modalities
        """
        logger = get_logger()
        logger.debug("=" * 80)
        logger.debug(f"[DEBUG] get_dataset_by_name called with dataset_name: '{dataset_name}'")
        logger.debug(f"[DEBUG] dataset_dir: {self.dataset_dir}")
        logger.debug(f"[DEBUG] default_text: '{self.default_text}'")
        
        dataset_path = Path(dataset_name)
        logger.debug(f"[DEBUG] Initial dataset_path: {dataset_path} (is_absolute: {dataset_path.is_absolute()}, exists: {dataset_path.exists()})")
        
        # Strategy (similar to FileDatasetLoader):
        # 1. If absolute path, use it directly
        # 2. If relative path exists, use it
        # 3. Otherwise, try to combine with dataset_dir (lab_calib)
        
        if dataset_path.is_absolute():
            # Case 1: Absolute path
            resolved_path = dataset_path
            logger.debug(f"[DEBUG] Case 1: Using absolute path directly: {resolved_path}")
            get_logger().info(f"Using absolute path: {resolved_path}")
        elif dataset_path.exists():
            # Case 2: Relative path that exists from current directory
            resolved_path = dataset_path.resolve()
            logger.debug(f"[DEBUG] Case 2: Relative path exists, resolved to: {resolved_path}")
            get_logger().info(f"Using existing relative path: {dataset_name} -> {resolved_path}")
        else:
            # Case 3: Try to combine with dataset_dir (lab_calib)
            resolved_path = self.dataset_dir / dataset_name
            logger.debug(f"[DEBUG] Case 3: Trying to combine with dataset_dir: {self.dataset_dir} / {dataset_name} = {resolved_path}")
            logger.debug(f"[DEBUG] Combined path exists: {os.path.exists(resolved_path)}")
            if os.path.exists(resolved_path):
                logger.debug(f"[DEBUG] Case 3a: Combined path exists, using: {resolved_path}")
                get_logger().info(f"Resolved short name: {dataset_name} -> {resolved_path}")
            else:
                # Path doesn't exist even after combining with dataset_dir
                logger.debug(f"[DEBUG] Case 3b: Combined path does not exist, trying fallback resolution")
                action_hint = (
                    f"Please check if the path '{dataset_name}' is correct "
                    f"or if it exists in {self.dataset_dir}"
                )
                resolved_path = self._resolve_path_with_fallback(
                    dataset_name, dataset_path, action_hint
                )

        # Ensure path exists
        logger.debug(f"[DEBUG] Final resolved_path: {resolved_path}")
        logger.debug(f"[DEBUG] resolved_path.exists(): {resolved_path.exists()}")
        logger.debug(f"[DEBUG] resolved_path.is_dir(): {resolved_path.is_dir()}")
        logger.debug(f"[DEBUG] resolved_path.is_file(): {resolved_path.is_file()}")
        if resolved_path.is_file():
            logger.debug(f"[DEBUG] resolved_path.suffix: '{resolved_path.suffix}'")
            logger.debug(f"[DEBUG] supported_data_extensions: {self.supported_data_extensions}")
        
        if not resolved_path.exists():
            logger.error(f"[DEBUG] Dataset path does not exist!")
            get_logger().error(f"Dataset path not found: {resolved_path}")
            raise InvalidDatasetError(
                f"Dataset path does not exist: {resolved_path}",
                action=f"Please check if the path '{resolved_path}' is correct and exists"
            )

        # Dispatch based on type
        if resolved_path.is_dir():
            # Type 2, 3, 4, 5, or 6: Directory (images only, images+json/jsonl, mixed, audio, or video)
            logger.debug(f"[DEBUG] Dispatching to _load_from_directory (Type 2/3/4/5/6/7)")
            resolved_path = get_valid_read_path(str(resolved_path), is_dir=True, check_user_stat=True)
            logger.debug(f"[DEBUG] Validated directory path: {resolved_path}")
            get_logger().info(f"Loading from directory: {resolved_path}")
            result = self._load_from_directory(resolved_path)
            logger.debug(f"[DEBUG] _load_from_directory returned {len(result)} samples")
            logger.debug("=" * 80)
            return result
        elif resolved_path.is_file() and resolved_path.suffix.lower() in self.supported_data_extensions:
            # Type 1: Pure text json/jsonl file
            file_suffix = resolved_path.suffix.lower()
            logger.debug(f"[DEBUG] Dispatching to _load_text_from_file (Type 1)")
            logger.debug(f"[DEBUG] File suffix: {file_suffix}")
            resolved_path = get_valid_read_path(str(resolved_path), is_dir=False, check_user_stat=True)
            logger.debug(f"[DEBUG] Validated file path: {resolved_path}")
            get_logger().info(f"Loading pure text dataset from {file_suffix} file: {resolved_path}")
            result = self._load_text_from_file(resolved_path, file_suffix=file_suffix)
            logger.debug(f"[DEBUG] _load_text_from_file returned {len(result)} samples")
            logger.debug("=" * 80)
            return result
        else:
            # Unknown type or unsupported file format
            logger.error(f"[DEBUG] Unsupported dataset type!")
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
                dataset.append(VlmCalibSample(text=item, image=None, audio=None, video=None))
                return True
            if isinstance(item, dict) and 'text' in item:
                dataset.append(VlmCalibSample(text=item['text'], image=None, audio=None, video=None))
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
        Load dataset from directory (Type 2, 3, 4, 5, 6, 7).
        
        Logic:
        - If has json/jsonl and (images+audios+videos):
          Type 7 (multimodal mixed with any combination of modalities)
        - If has json/jsonl and only images: Type 3 or 4 (images with custom text, or mixed)
        - If no json/jsonl and only images: Type 2 (pure images with default text)
        - If no json/jsonl and only audios: Type 5 (pure audio with default text)
        - If no json/jsonl and only videos: Type 6 (pure video with default text)
        
        Args:
            directory: Path to directory
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text="...", image="..." or None, audio="..." or None, video="..." or None), ...]
        """
        logger = get_logger()
        logger.debug(f"[DEBUG] _load_from_directory called with directory: {directory}")
        directory = Path(get_valid_read_path(str(directory), is_dir=True, check_user_stat=True))
        logger.debug(f"[DEBUG] Validated directory path: {directory}")
        logger.debug(f"[DEBUG] Scanning directory contents...")
        
        all_files = list(directory.iterdir())
        logger.debug(f"[DEBUG] Total files/dirs in directory: {len(all_files)}")
        for item in all_files:
            logger.debug(f"[DEBUG]   - {item.name} (is_file: {item.is_file()}, suffix: '{item.suffix}')")
        
        # Find images in directory
        image_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_image_extensions
        ]
        logger.debug(f"[DEBUG] Found {len(image_files)} image files: {[f.name for f in image_files]}")
        
        # Find audio in directory
        audio_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_audio_extensions
        ]
        logger.debug(f"[DEBUG] Found {len(audio_files)} audio files: {[f.name for f in audio_files]}")

        # Find videos in directory
        video_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_video_extensions
        ]
        logger.debug(f"[DEBUG] Found {len(video_files)} video files: {[f.name for f in video_files]}")

        # Find json/jsonl files in directory
        data_files = [
            f
            for f in directory.iterdir()
            if f.is_file() and f.suffix.lower() in self.supported_data_extensions
        ]
        logger.debug(f"[DEBUG] Found {len(data_files)} data files: {[f.name for f in data_files]}")
        
        if len(data_files) > 1:
            logger.warning(
                f"Found multiple json/jsonl files in {directory}, using first one: {data_files[0].name}"
            )
        
        if data_files:
            # Check if this is Type 7: multimodal mixed (has json/jsonl and multiple modality types)
            has_multiple_modalities = (
                (len(image_files) > 0 and len(audio_files) > 0) or
                (len(image_files) > 0 and len(video_files) > 0) or
                (len(audio_files) > 0 and len(video_files) > 0) or
                (len(image_files) > 0 and len(audio_files) > 0 and len(video_files) > 0)
            )
            logger.debug(f"[DEBUG] has_multiple_modalities: {has_multiple_modalities}")
            logger.debug(f"[DEBUG]   - images>0 and audios>0: {len(image_files) > 0 and len(audio_files) > 0}")
            logger.debug(f"[DEBUG]   - images>0 and videos>0: {len(image_files) > 0 and len(video_files) > 0}")
            logger.debug(f"[DEBUG]   - audios>0 and videos>0: {len(audio_files) > 0 and len(video_files) > 0}")
            logger.debug(f"[DEBUG]   - all three: {len(image_files) > 0 and len(audio_files) > 0 and len(video_files) > 0}")
            
            if has_multiple_modalities:
                # Type 7: Multimodal mixed dataset
                data_file = data_files[0]
                file_suffix = data_file.suffix.lower()
                logger.debug(f"[DEBUG] Type 7 detected: Multimodal mixed dataset")
                logger.debug(f"[DEBUG] Data file: {data_file.name}, suffix: {file_suffix}")
                get_logger().info(
                    f"Found data file: {data_file.name}, loading multimodal mixed dataset "
                    f"(images: {len(image_files)}, audios: {len(audio_files)}, videos: {len(video_files)})"
                )
                result = self._load_multimodal_mixed_from_jsonl(
                    data_file, directory, image_files, audio_files, video_files, file_suffix=file_suffix
                )
                logger.debug(f"[DEBUG] _load_multimodal_mixed_from_jsonl returned {len(result)} samples")
                return result
            elif image_files:
                # Type 3 or 4: Has json/jsonl file and only images
                data_file = data_files[0]
                file_suffix = data_file.suffix.lower()
                get_logger().info(f"Found data file: {data_file.name}, loading mixed/image-text dataset")
                return self._load_mixed_from_jsonl(data_file, directory, image_files, file_suffix=file_suffix)
            else:
                # Has json/jsonl but no images - treat as Type 7 anyway (may have audio/video only)
                data_file = data_files[0]
                file_suffix = data_file.suffix.lower()
                get_logger().info(
                    f"Found data file: {data_file.name}, loading multimodal mixed dataset "
                    f"(images: {len(image_files)}, audios: {len(audio_files)}, videos: {len(video_files)})"
                )
                return self._load_multimodal_mixed_from_jsonl(
                    data_file, directory, image_files, audio_files, video_files, file_suffix=file_suffix
                )
        elif image_files:
            # Type 2: Pure images, no json/jsonl
            get_logger().info(f"No data file found, using default text for {len(image_files)} images")
            return self._load_images_with_default_text(image_files)
        elif audio_files:
            # Type 5: Pure audios, no json/jsonl
            get_logger().info(f"No data file found, using default text for {len(audio_files)} audio")
            return self._load_audio_with_default_text(audio_files)
        elif video_files:
            # Type 6: Pure videos, no json/jsonl
            get_logger().info(f"No data file found, using default text for {len(video_files)} video")
            return self._load_video_with_default_text(video_files)
        else:
            raise InvalidDatasetError(
                f"No images or audios or videos files found in directory: {directory}",
                action="Ensure directory contains images (.jpg/.jpeg/.png) or audios (.wav/.mp3) or videos (.mp4)"
            )
    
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
    
    def _load_audio_with_default_text(self, audio_files: List[Path]) -> List[VlmCalibSample]:
        """
        Load audio with default text prompt (Type 5).
        
        Args:
            audio_files: List of audio file paths
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text=default_text, audio="/path/to/audio.wav"), ...]
        """
        get_logger().info(f"Loading {len(audio_files)} audio: '{self.default_text}'")
        
        return [
            VlmCalibSample(text=self.default_text, audio=str(audio_path))
            for audio_path in sorted(audio_files)
        ]
    
    def _load_video_with_default_text(self, video_files: List[Path]) -> List[VlmCalibSample]:
        """
        Load video with default text prompt (Type 5).
        
        Args:
            video_files: List of video file paths
        
        Returns:
            List of VlmCalibSample: [VlmCalibSample(text=default_text, video="/path/to/video.mp4"), ...]
        """
        get_logger().info(f"Loading {len(video_files)} video: '{self.default_text}'")
        
        return [
            VlmCalibSample(text=self.default_text, video=str(video_path))
            for video_path in sorted(video_files)
        ]

    def _load_mixed_from_jsonl(
        self, 
        jsonl_path: Union[Path, str], 
        base_directory: Path,
        available_images: List[Path],
        file_suffix: str = ".jsonl"
    ) -> List[VlmCalibSample]:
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
        
        # Build image filename lookup for validation
        image_filenames = {img.name: img for img in available_images}
        
        dataset: List[VlmCalibSample] = []
        image_entries_count = 0
        text_only_count = 0

        def _accumulate(entry_tuple):
            nonlocal image_entries_count, text_only_count
            entry, is_image, is_text = entry_tuple
            if entry is None:
                return
            dataset.append(entry)
            image_entries_count += is_image
            text_only_count += is_text
        
        if file_suffix == ".jsonl":
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    entry_tuple = self._parse_jsonl_line(
                        line=line,
                        line_num=line_num,
                        base_directory=base_directory,
                        image_filenames=image_filenames
                    )
                    _accumulate(entry_tuple)
        else:
            # .json: whole-file JSON; support single item or list of items
            try:
                with open(jsonl_path, 'r', encoding='utf-8') as f:
                    content = json.load(f)
            except json.JSONDecodeError as e:
                raise InvalidDatasetError(
                    f"Failed to parse JSON file: {jsonl_path}",
                    action=f"Ensure the file is a valid JSON value (list/dict/string): {e}"
                ) from e
            except Exception as e:
                raise InvalidDatasetError(
                    f"Failed to read JSON file: {jsonl_path}",
                    action="Ensure the file is accessible and valid JSON"
                ) from e

            def _parse_item(item, hint: str):
                # Plain string -> text-only
                if isinstance(item, str):
                    return VlmCalibSample(text=item, image=None), 0, 1

                # Dict cases
                if isinstance(item, dict):
                    has_image = 'image' in item
                    has_text = 'text' in item

                    # Text-only dict
                    if not has_image and has_text:
                        return VlmCalibSample(text=item['text'], image=None), 0, 1

                    # Image + optional text
                    if has_image:
                        image_ref = item['image']
                        text_val = item.get('text', self.default_text)

                        resolved = self._resolve_image_path(image_ref, base_directory, image_filenames, hint)
                        if resolved is None:
                            return None, 0, 0

                        return VlmCalibSample(text=text_val, image=resolved), 1, 0

                    get_logger().warning(f"{hint}: Missing both 'image' and 'text' fields, skipping")
                    return None, 0, 0

                get_logger().warning(f"{hint}: Invalid format (expected string or dict), skipping")
                return None, 0, 0

            if isinstance(content, list):
                for idx, item in enumerate(content, 1):
                    _accumulate(_parse_item(item, f"Index {idx}"))
            else:
                _accumulate(_parse_item(content, "Root"))
        
        if not dataset:
            raise InvalidDatasetError(
                f"No valid entries found in JSONL file: {jsonl_path}",
                action="Check each line: allow plain string, {\"text\": ...}, or {\"image\": ..., \"text\": ...}"
            )
        
        # Validate Type 3 vs Type 4
        if text_only_count == 0:
            # Type 3: Pure images with custom text
            get_logger().info(
                f"Loaded Type 3 dataset: {image_entries_count} images with custom text"
            )
            
            # Check if image count matches
            if image_entries_count != len(available_images):
                get_logger().warning(
                    f"Image count mismatch: JSONL has {image_entries_count} entries, "
                    f"directory has {len(available_images)} images"
                )
        else:
            # Type 4: Mixed dataset
            get_logger().info(
                f"Loaded Type 4 dataset: {image_entries_count} image+text samples, "
                f"{text_only_count} text-only samples"
            )
        
        return dataset

    def _parse_jsonl_line(
        self,
        line: str,
        line_num: int,
        base_directory: Path,
        image_filenames: Dict[str, Path],
    ) -> Tuple[Optional[VlmCalibSample], int, int]:
        """
        Parse a single jsonl line and return (entry, is_image_entry, is_text_entry).
        Returns (None, 0, 0) if the line is invalid or should be skipped.
        """
        line = line.strip()
        if not line:
            return None, 0, 0

        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            get_logger().warning(f"Line {line_num}: Invalid JSON - {e}, skipping")
            return None, 0, 0
        except Exception as e:
            get_logger().warning(f"Line {line_num}: Error - {e}, skipping")
            return None, 0, 0

        # Case 1: plain string -> text-only
        if isinstance(item, str):
            return VlmCalibSample(text=item, image=None), 0, 1

        # Case 2: dict
        if isinstance(item, dict):
            if 'image' in item:
                resolved = self._resolve_image_path(
                    item['image'],
                    base_directory,
                    image_filenames,
                    hint=f"Line {line_num}"
                )
                if resolved is None:
                    return None, 0, 0
                text = item.get('text', self.default_text)
                return VlmCalibSample(text=text, image=resolved), 1, 0

            if 'text' in item:
                return VlmCalibSample(text=item['text'], image=None), 0, 1

            get_logger().warning(
                f"Line {line_num}: Missing both 'image' and 'text' fields, skipping"
            )
            return None, 0, 0

        get_logger().warning(
            f"Line {line_num}: Invalid format (expected string or dict), skipping"
        )
        return None, 0, 0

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
        logger = get_logger()
        logger.debug(f"[DEBUG]       _resolve_image_path: image_ref='{image_ref}', base_directory={base_directory}")
        image_path = Path(image_ref)
        logger.debug(f"[DEBUG]       image_path.is_absolute(): {image_path.is_absolute()}")
        logger.debug(f"[DEBUG]       image_path.name: '{image_path.name}'")
        logger.debug(f"[DEBUG]       image_path.name in image_filenames: {image_path.name in image_filenames}")
        
        if not image_path.is_absolute():
            if image_path.name in image_filenames:
                resolved_image = image_filenames[image_path.name]
                logger.debug(f"[DEBUG]       Found in image_filenames: {resolved_image}")
            else:
                resolved_image = base_directory / image_ref
                logger.debug(f"[DEBUG]       Not in image_filenames, trying base_directory: {resolved_image}")
                if not resolved_image.exists():
                    logger.warning(f"[DEBUG]       Image file does not exist: {resolved_image}")
                    get_logger().warning(f"{hint}: Image '{image_ref}' not found in directory, skipping")
                    return None
        else:
            resolved_image = image_path
            logger.debug(f"[DEBUG]       Absolute path, using directly: {resolved_image}")
            if not resolved_image.exists():
                logger.warning(f"[DEBUG]       Image file does not exist: {resolved_image}")
                get_logger().warning(f"{hint}: Image path '{image_ref}' does not exist, skipping")
                return None

        logger.debug(f"[DEBUG]       resolved_image.exists(): {resolved_image.exists()}")
        try:
            validated_path = get_valid_read_path(str(resolved_image))
            logger.debug(f"[DEBUG]       Validated image path: {validated_path}")
            return validated_path
        except Exception as e:
            logger.warning(f"[DEBUG]       Validation failed: {e}")
            get_logger().warning(f"{hint}: Failed to validate image path '{resolved_image}': {e}, skipping")
            return None

    def _load_multimodal_mixed_from_jsonl(
        self,
        jsonl_path: Union[Path, str],
        base_directory: Path,
        available_images: List[Path],
        available_audios: List[Path],
        available_videos: List[Path],
        file_suffix: str = ".jsonl"
    ) -> List[VlmCalibSample]:
        """
        Load multimodal mixed dataset from JSONL/JSON file (Type 7).
        
        Supports any combination of text, image, audio, and video modalities.
        
        JSONL/JSON format examples:
        - Text-only: "Who are you?" or {"text": "Who are you?"}
        - Image+text: {"image": "img.jpg", "text": "What is this?"}
        - Audio+text: {"audio": "audio.wav", "text": "Describe this audio."}
        - Video+text: {"video": "video.mp4", "text": "Describe this video."}
        - Image+audio+text: {"image": "img.jpg", "audio": "audio.wav", "text": "..."}
        - Image+video+text: {"image": "img.jpg", "video": "video.mp4", "text": "..."}
        - Audio+video+text: {"audio": "audio.wav", "video": "video.mp4", "text": "..."}
        - All modalities: {"image": "img.jpg", "audio": "audio.wav", "video": "video.mp4", "text": "..."}
        
        Notes:
        - If 'text' field is missing, uses default_text from config
        - At least 'text' or one modality (image/audio/video) must be present
        - Invalid file paths are skipped with warnings
        - Supports both relative and absolute paths for media files
        
        Args:
            jsonl_path: Path to JSONL/JSON file
            base_directory: Base directory for resolving relative file paths
            available_images: List of available image files in directory (for validation)
            available_audios: List of available audio files in directory (for validation)
            available_videos: List of available video files in directory (for validation)
            file_suffix: File suffix (".jsonl" or ".json")
        
        Returns:
            List of VlmCalibSample with any combination of modalities:
            [
                VlmCalibSample(text="...", image="/path/to/img.jpg", audio="/path/to/audio.wav", video="/path/to/video.mp4"),
                VlmCalibSample(text="...", image="/path/to/img.jpg", audio=None, video=None),
                VlmCalibSample(text="...", image=None, audio="/path/to/audio.wav", video=None),
                ...
            ]
            
            Format: [{"text": default_text, "video": "/path/to/video.mp4", "audio": "/path/to/audio.wav", "image": "/path/to/img.jpg"}, ...]
        """
        logger = get_logger()
        logger.debug(f"[DEBUG] _load_multimodal_mixed_from_jsonl called")
        logger.debug(f"[DEBUG]   jsonl_path: {jsonl_path}")
        logger.debug(f"[DEBUG]   base_directory: {base_directory}")
        logger.debug(f"[DEBUG]   available_images: {[img.name for img in available_images]}")
        logger.debug(f"[DEBUG]   available_audios: {[audio.name for audio in available_audios]}")
        logger.debug(f"[DEBUG]   available_videos: {[video.name for video in available_videos]}")
        logger.debug(f"[DEBUG]   file_suffix: {file_suffix}")
        logger.debug(f"[DEBUG]   default_text: '{self.default_text}'")
        
        jsonl_path = get_valid_read_path(str(jsonl_path))
        logger.debug(f"[DEBUG] Validated jsonl_path: {jsonl_path}")
        
        # Build filename lookups for validation
        image_filenames = {img.name: img for img in available_images}
        audio_filenames = {audio.name: audio for audio in available_audios}
        video_filenames = {video.name: video for video in available_videos}
        logger.debug(f"[DEBUG] Built filename lookups:")
        logger.debug(f"[DEBUG]   image_filenames keys: {list(image_filenames.keys())}")
        logger.debug(f"[DEBUG]   audio_filenames keys: {list(audio_filenames.keys())}")
        logger.debug(f"[DEBUG]   video_filenames keys: {list(video_filenames.keys())}")
        
        dataset: List[VlmCalibSample] = []
        multimodal_count = 0
        text_only_count = 0
        
        def _accumulate(entry):
            nonlocal multimodal_count, text_only_count
            if entry is None:
                logger.debug(f"[DEBUG]   Entry is None, skipping")
                return
            dataset.append(entry)
            logger.debug(f"[DEBUG]   Accumulated entry #{len(dataset)}: text='{entry.text[:50] if entry.text else None}...', "
                        f"image={entry.image}, audio={entry.audio}, video={entry.video}")
            if entry.image is None and entry.audio is None and entry.video is None:
                text_only_count += 1
            else:
                multimodal_count += 1
        
        if file_suffix == ".jsonl":
            logger.debug(f"[DEBUG] Processing JSONL file line by line...")
            with open(jsonl_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f, 1):
                    logger.debug(f"[DEBUG] Processing line {line_num}: {line.strip()[:100]}")
                    entry = self._parse_multimodal_jsonl_line(
                        line=line,
                        line_num=line_num,
                        base_directory=base_directory,
                        image_filenames=image_filenames,
                        audio_filenames=audio_filenames,
                        video_filenames=video_filenames
                    )
                    _accumulate(entry)
        else:
            # .json: whole-file JSON; support single item or list of items
            try:
                with open(jsonl_path, 'r', encoding='utf-8') as f:
                    content = json.load(f)
            except json.JSONDecodeError as e:
                raise InvalidDatasetError(
                    f"Failed to parse JSON file: {jsonl_path}",
                    action=f"Ensure the file is a valid JSON value (list/dict/string): {e}"
                ) from e
            except Exception as e:
                raise InvalidDatasetError(
                    f"Failed to read JSON file: {jsonl_path}",
                    action="Ensure the file is accessible and valid JSON"
                ) from e

            def _parse_item(item, hint: str):
                # Plain string -> text-only
                if isinstance(item, str):
                    return VlmCalibSample(text=item, image=None, audio=None, video=None)

                # Dict cases
                if isinstance(item, dict):
                    has_text = 'text' in item
                    text_val = item.get('text', self.default_text) if has_text else self.default_text
                    
                    # Resolve image path if present
                    image_path = None
                    if 'image' in item:
                        image_ref = item['image']
                        image_path = self._resolve_image_path(
                            image_ref, base_directory, image_filenames, hint
                        )
                    
                    # Resolve audio path if present
                    audio_path = None
                    if 'audio' in item:
                        audio_ref = item['audio']
                        audio_path = self._resolve_audio_path(
                            audio_ref, base_directory, audio_filenames, hint
                        )
                    
                    # Resolve video path if present
                    video_path = None
                    if 'video' in item:
                        video_ref = item['video']
                        video_path = self._resolve_video_path(
                            video_ref, base_directory, video_filenames, hint
                        )
                    
                    return VlmCalibSample(
                        text=text_val,
                        image=image_path,
                        audio=audio_path,
                        video=video_path
                    )

                get_logger().warning(f"{hint}: Invalid format (expected string or dict), skipping")
                return None

            if isinstance(content, list):
                for idx, item in enumerate(content, 1):
                    _accumulate(_parse_item(item, f"Index {idx}"))
            else:
                _accumulate(_parse_item(content, "Root"))
        
        if not dataset:
            raise InvalidDatasetError(
                f"No valid entries found in JSONL/JSON file: {jsonl_path}",
                action="Check each entry: allow plain string, {\"text\": ...}, or any combination of "
                       "{\"image\": ..., \"audio\": ..., \"video\": ..., \"text\": ...}"
            )
        
        logger.debug(f"[DEBUG] Final statistics:")
        logger.debug(f"[DEBUG]   Total samples: {len(dataset)}")
        logger.debug(f"[DEBUG]   Multimodal samples: {multimodal_count}")
        logger.debug(f"[DEBUG]   Text-only samples: {text_only_count}")
        logger.debug(f"[DEBUG] Sample details:")
        for idx, sample in enumerate(dataset, 1):
            logger.debug(f"[DEBUG]   Sample {idx}: text='{sample.text[:50] if sample.text else None}...', "
                        f"image={sample.image}, audio={sample.audio}, video={sample.video}")
        
        get_logger().info(
            f"Loaded multimodal mixed dataset: {multimodal_count} multimodal samples, "
            f"{text_only_count} text-only samples"
        )
        
        return dataset

    def _parse_multimodal_jsonl_line(
        self,
        line: str,
        line_num: int,
        base_directory: Path,
        image_filenames: Dict[str, Path],
        audio_filenames: Dict[str, Path],
        video_filenames: Dict[str, Path],
    ) -> Optional[VlmCalibSample]:
        """
        Parse a single jsonl line for multimodal entries and return VlmCalibSample.
        Returns None if the line is invalid or should be skipped.
        
        Supports any combination of text, image, audio, video fields.
        """
        logger = get_logger()
        logger.debug(f"[DEBUG]     _parse_multimodal_jsonl_line line {line_num}: '{line.strip()}'")
        line = line.strip()
        if not line:
            logger.debug(f"[DEBUG]     Empty line, returning None")
            return None

        try:
            item = json.loads(line)
            logger.debug(f"[DEBUG]     Parsed JSON: type={type(item)}, value={item}")
        except json.JSONDecodeError as e:
            logger.warning(f"[DEBUG]     Line {line_num}: Invalid JSON - {e}, skipping")
            get_logger().warning(f"Line {line_num}: Invalid JSON - {e}, skipping")
            return None
        except Exception as e:
            logger.warning(f"[DEBUG]     Line {line_num}: Error - {e}, skipping")
            get_logger().warning(f"Line {line_num}: Error - {e}, skipping")
            return None

        # Case 1: plain string -> text-only
        if isinstance(item, str):
            logger.debug(f"[DEBUG]     Case 1: Plain string -> text-only sample")
            result = VlmCalibSample(text=item, image=None, audio=None, video=None)
            logger.debug(f"[DEBUG]     Created VlmCalibSample: text='{result.text}', image=None, audio=None, video=None")
            return result

        # Case 2: dict with any combination of modalities
        if isinstance(item, dict):
            logger.debug(f"[DEBUG]     Case 2: Dict with keys: {list(item.keys())}")
            has_text = 'text' in item
            text_val = item.get('text', self.default_text) if has_text else self.default_text
            logger.debug(f"[DEBUG]     Text field: has_text={has_text}, text_val='{text_val}'")
            
            # Resolve image path if present
            image_path = None
            if 'image' in item:
                image_ref = item['image']
                logger.debug(f"[DEBUG]     Resolving image: image_ref='{image_ref}'")
                image_path = self._resolve_image_path(
                    image_ref,
                    base_directory,
                    image_filenames,
                    hint=f"Line {line_num}"
                )
                logger.debug(f"[DEBUG]     Resolved image_path: {image_path}")
            
            # Resolve audio path if present
            audio_path = None
            if 'audio' in item:
                audio_ref = item['audio']
                logger.debug(f"[DEBUG]     Resolving audio: audio_ref='{audio_ref}'")
                audio_path = self._resolve_audio_path(
                    audio_ref,
                    base_directory,
                    audio_filenames,
                    hint=f"Line {line_num}"
                )
                logger.debug(f"[DEBUG]     Resolved audio_path: {audio_path}")
            
            # Resolve video path if present
            video_path = None
            if 'video' in item:
                video_ref = item['video']
                logger.debug(f"[DEBUG]     Resolving video: video_ref='{video_ref}'")
                video_path = self._resolve_video_path(
                    video_ref,
                    base_directory,
                    video_filenames,
                    hint=f"Line {line_num}"
                )
                logger.debug(f"[DEBUG]     Resolved video_path: {video_path}")
            
            result = VlmCalibSample(
                text=text_val,
                image=image_path,
                audio=audio_path,
                video=video_path
            )
            logger.debug(f"[DEBUG]     Created VlmCalibSample: text='{result.text}', "
                        f"image={result.image}, audio={result.audio}, video={result.video}")
            return result

        logger.warning(f"[DEBUG]     Invalid format (expected string or dict), skipping")
        get_logger().warning(
            f"Line {line_num}: Invalid format (expected string or dict), skipping"
        )
        return None

    def _resolve_audio_path(
        self,
        audio_ref: str,
        base_directory: Path,
        audio_filenames: Dict[str, Path],
        hint: str
    ) -> Optional[str]:
        """
        Resolve and validate audio path for multimodal json/jsonl entries.
        Returns validated path (str) or None if invalid.
        """
        logger = get_logger()
        logger.debug(f"[DEBUG]       _resolve_audio_path: audio_ref='{audio_ref}', base_directory={base_directory}")
        audio_path = Path(audio_ref)
        logger.debug(f"[DEBUG]       audio_path.is_absolute(): {audio_path.is_absolute()}")
        logger.debug(f"[DEBUG]       audio_path.name: '{audio_path.name}'")
        logger.debug(f"[DEBUG]       audio_path.name in audio_filenames: {audio_path.name in audio_filenames}")
        
        if not audio_path.is_absolute():
            if audio_path.name in audio_filenames:
                resolved_audio = audio_filenames[audio_path.name]
                logger.debug(f"[DEBUG]       Found in audio_filenames: {resolved_audio}")
            else:
                resolved_audio = base_directory / audio_ref
                logger.debug(f"[DEBUG]       Not in audio_filenames, trying base_directory: {resolved_audio}")
                if not resolved_audio.exists():
                    logger.warning(f"[DEBUG]       Audio file does not exist: {resolved_audio}")
                    get_logger().warning(f"{hint}: Audio '{audio_ref}' not found in directory, skipping")
                    return None
        else:
            resolved_audio = audio_path
            logger.debug(f"[DEBUG]       Absolute path, using directly: {resolved_audio}")
            if not resolved_audio.exists():
                logger.warning(f"[DEBUG]       Audio file does not exist: {resolved_audio}")
                get_logger().warning(f"{hint}: Audio path '{audio_ref}' does not exist, skipping")
                return None

        logger.debug(f"[DEBUG]       resolved_audio.exists(): {resolved_audio.exists()}")
        try:
            validated_path = get_valid_read_path(str(resolved_audio))
            logger.debug(f"[DEBUG]       Validated audio path: {validated_path}")
            return validated_path
        except Exception as e:
            logger.warning(f"[DEBUG]       Validation failed: {e}")
            get_logger().warning(f"{hint}: Failed to validate audio path '{resolved_audio}': {e}, skipping")
            return None

    def _resolve_video_path(
        self,
        video_ref: str,
        base_directory: Path,
        video_filenames: Dict[str, Path],
        hint: str
    ) -> Optional[str]:
        """
        Resolve and validate video path for multimodal json/jsonl entries.
        Returns validated path (str) or None if invalid.
        """
        logger = get_logger()
        logger.debug(f"[DEBUG]       _resolve_video_path: video_ref='{video_ref}', base_directory={base_directory}")
        video_path = Path(video_ref)
        logger.debug(f"[DEBUG]       video_path.is_absolute(): {video_path.is_absolute()}")
        logger.debug(f"[DEBUG]       video_path.name: '{video_path.name}'")
        logger.debug(f"[DEBUG]       video_path.name in video_filenames: {video_path.name in video_filenames}")
        
        if not video_path.is_absolute():
            if video_path.name in video_filenames:
                resolved_video = video_filenames[video_path.name]
                logger.debug(f"[DEBUG]       Found in video_filenames: {resolved_video}")
            else:
                resolved_video = base_directory / video_ref
                logger.debug(f"[DEBUG]       Not in video_filenames, trying base_directory: {resolved_video}")
                if not resolved_video.exists():
                    logger.warning(f"[DEBUG]       Video file does not exist: {resolved_video}")
                    get_logger().warning(f"{hint}: Video '{video_ref}' not found in directory, skipping")
                    return None
        else:
            resolved_video = video_path
            logger.debug(f"[DEBUG]       Absolute path, using directly: {resolved_video}")
            if not resolved_video.exists():
                logger.warning(f"[DEBUG]       Video file does not exist: {resolved_video}")
                get_logger().warning(f"{hint}: Video path '{video_ref}' does not exist, skipping")
                return None

        logger.debug(f"[DEBUG]       resolved_video.exists(): {resolved_video.exists()}")
        try:
            validated_path = get_valid_read_path(str(resolved_video))
            logger.debug(f"[DEBUG]       Validated video path: {validated_path}")
            return validated_path
        except Exception as e:
            logger.warning(f"[DEBUG]       Validation failed: {e}")
            get_logger().warning(f"{hint}: Failed to validate video path '{resolved_video}': {e}, skipping")
            return None