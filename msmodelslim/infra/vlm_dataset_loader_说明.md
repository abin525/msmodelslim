# VLM 数据集加载器详细说明

## 概述

`vlm_dataset_loader.py` 是一个用于加载多模态视觉语言模型（VLM）校准数据集的工具。它支持加载包含文本、图像、音频和视频的多种格式的校准数据。

## 核心数据结构

### VlmCalibSample

```python
@dataclass
class VlmCalibSample:
    text: str                    # 文本提示（必需）
    image: Optional[str] = None  # 图像路径（可选）
    audio: Optional[str] = None  # 音频路径（可选）
    video: Optional[str] = None  # 视频路径（可选）
```

这是校准样本的基本数据结构，支持四种模态的任意组合。

## 主要功能详解

### 1. VLMDatasetLoader 类

#### 初始化 (`__init__`)

```python
def __init__(self, dataset_dir: Optional[Path] = None, default_text: str = "Describe this image in detail."):
```

**功能：**
- 初始化数据集加载器
- 设置支持的文件扩展名：
  - 图像：`.jpg`, `.jpeg`, `.png`
  - 音频：`.wav`, `.mp3`, `.flac`, `.m4a`
  - 视频：`.mp4`, `.avi`, `.mov`, `.mkv`
  - 数据文件：`.json`, `.jsonl`

**参数：**
- `dataset_dir`: 数据集目录（可选），用于解析相对路径
- `default_text`: 默认文本提示，用于没有自定义文本的样本

#### 2. get_dataset_by_name 方法

**功能：**
根据数据集名称或路径加载数据集。

**路径解析策略：**
1. 如果是绝对路径，直接使用
2. 如果是相对路径且存在，使用该路径
3. 否则，尝试与 `dataset_dir`（如 `lab_calib`）组合

**支持的数据类型：**
- 目录：包含图像/音频/视频文件的目录
- JSON/JSONL 文件：包含文本或多模态数据的文件

**处理流程：**
```
输入路径 → 路径解析 → 判断类型（目录/文件）→ 分发到相应的加载方法
```

### 3. 数据加载方法详解

#### 3.1 _load_text_from_file

**功能：**
从 JSON/JSONL 文件加载纯文本数据集。

**支持的格式：**
- JSONL（每行一个 JSON）：
  ```jsonl
  "Who are you?"
  {"text": "What is AI?"}
  ```
- JSON（整个文件）：
  ```json
  ["Who are you?", {"text": "What is AI?"}]
  ```

**处理逻辑：**
1. 逐行/逐项解析 JSON
2. 字符串 → 纯文本样本
3. 字典（包含 `text` 字段）→ 文本样本（可包含其他模态字段）

#### 3.2 _load_from_directory

**功能：**
从目录加载数据集，自动检测目录中的文件类型。

**检测逻辑：**
```
目录扫描
├── 查找 JSON/JSONL 文件
│   └── 有 → 调用 _load_mixed_from_jsonl（混合多模态）
└── 无 JSON/JSONL
    ├── 有图像 + 音频 + 视频 → 全模态（默认文本）
    ├── 只有图像 → 纯图像（默认文本）
    ├── 只有音频 → 纯音频（默认文本）
    └── 只有视频 → 纯视频（默认文本）
```

**新增功能：**
- 自动检测音频和视频文件
- 支持全模态数据加载（图像+音频+视频）

#### 3.3 _load_mixed_from_jsonl

**功能：**
从 JSON/JSONL 文件加载混合多模态数据集。

**支持的格式：**
```jsonl
# 纯文本
"Who are you?"
{"text": "What is AI?"}

# 图像+文本
{"image": "img.jpg", "text": "Describe this image."}

# 音频+文本
{"audio": "audio.wav", "text": "Listen to this."}

# 视频+文本
{"video": "video.mp4", "text": "Watch this."}

# 全模态（图像+音频+视频+文本）
{"image": "img.jpg", "audio": "audio.wav", "video": "video.mp4", "text": "Analyze this multimodal content."}

# 任意模态组合
{"image": "img.jpg", "audio": "audio.wav", "text": "Describe image and audio."}
```

**处理流程：**
1. 解析 JSON/JSONL 文件
2. 对每个条目：
   - 提取文本字段
   - 解析图像路径（如果存在）
   - 解析音频路径（如果存在）
   - 解析视频路径（如果存在）
   - 验证所有路径的有效性
3. 创建 `VlmCalibSample` 对象
4. 统计各类型样本数量

**新增功能：**
- 支持解析 `audio` 和 `video` 字段
- 支持全模态样本检测和统计
- 统一的媒体路径解析方法

#### 3.4 _load_full_multimodal_with_default_text

**功能：**
使用默认文本加载全模态数据集（图像+音频+视频）。

**处理逻辑：**
1. 按索引配对图像、音频、视频文件
2. 如果文件数量不匹配，使用可用的文件创建样本
3. 为每个配对创建包含所有模态的样本

**示例：**
```python
# 目录结构：
# images/  -> img1.jpg, img2.jpg
# audios/  -> audio1.wav, audio2.wav
# videos/  -> video1.mp4, video2.mp4

# 结果：
# [
#   VlmCalibSample(text=default_text, image="img1.jpg", audio="audio1.wav", video="video1.mp4"),
#   VlmCalibSample(text=default_text, image="img2.jpg", audio="audio2.wav", video="video2.mp4")
# ]
```

### 4. 路径解析方法

#### 4.1 _resolve_media_path

**功能：**
统一的媒体文件路径解析方法，支持图像、音频、视频。

**解析策略：**
1. 如果是相对路径：
   - 首先在文件名查找表中查找
   - 如果找不到，尝试在基目录中查找
2. 如果是绝对路径：
   - 直接验证路径是否存在
3. 使用 `get_valid_read_path` 验证路径安全性

**新增功能：**
- 统一的路径解析逻辑
- 支持所有媒体类型
- 详细的错误日志

#### 4.2 _resolve_image_path

**功能：**
向后兼容的图像路径解析方法（调用 `_resolve_media_path`）。

## 新增的全模态处理功能

### 1. 扩展的 VlmCalibSample

现在支持四种模态：
- `text`: 文本（必需）
- `image`: 图像（可选）
- `audio`: 音频（可选）
- `video`: 视频（可选）

### 2. 全模态数据加载

支持以下场景：

#### 场景 1: 目录中的全模态文件
```
data/
├── images/
│   ├── img1.jpg
│   └── img2.jpg
├── audios/
│   ├── audio1.wav
│   └── audio2.wav
└── videos/
    ├── video1.mp4
    └── video2.mp4
```

自动检测并创建全模态样本。

#### 场景 2: JSONL 中的全模态条目
```jsonl
{"text": "Analyze this", "image": "img.jpg", "audio": "audio.wav", "video": "video.mp4"}
```

解析并验证所有模态路径。

#### 场景 3: 混合模态组合
```jsonl
{"text": "Text only"}
{"text": "Image", "image": "img.jpg"}
{"text": "Audio", "audio": "audio.wav"}
{"text": "Video", "video": "video.mp4"}
{"text": "Full multimodal", "image": "img.jpg", "audio": "audio.wav", "video": "video.mp4"}
```

支持任意模态组合。

### 3. 统计信息

加载完成后会输出详细的统计信息：
- 图像条目数量
- 音频条目数量
- 视频条目数量
- 全模态条目数量
- 纯文本条目数量

## 使用示例

### 示例 1: 加载全模态目录

```python
from msmodelslim.infra.vlm_dataset_loader import VLMDatasetLoader

loader = VLMDatasetLoader()
dataset = loader.get_dataset_by_name("/path/to/multimodal/data")

# dataset 包含全模态样本
for sample in dataset:
    print(f"Text: {sample.text}")
    print(f"Image: {sample.image}")
    print(f"Audio: {sample.audio}")
    print(f"Video: {sample.video}")
```

### 示例 2: 加载 JSONL 文件

```jsonl
{"text": "Analyze this content", "image": "img1.jpg", "audio": "audio1.wav", "video": "video1.mp4"}
{"text": "Describe the image", "image": "img2.jpg"}
{"text": "Listen to this", "audio": "audio2.wav"}
```

```python
loader = VLMDatasetLoader()
dataset = loader.get_dataset_by_name("/path/to/data.jsonl")
```

### 示例 3: 创建全模态样本

```python
from msmodelslim.infra.vlm_dataset_loader import VlmCalibSample

# 全模态样本
sample = VlmCalibSample(
    text="请分析这个多模态内容",
    image="/path/to/image.jpg",
    audio="/path/to/audio.wav",
    video="/path/to/video.mp4"
)
```

## 错误处理

所有方法都包含完善的错误处理：

1. **路径验证：**
   - 检查路径是否存在
   - 验证文件权限
   - 检查文件扩展名

2. **JSON 解析：**
   - 捕获 JSON 解析错误
   - 跳过无效行并记录警告
   - 提供详细的错误信息

3. **文件查找：**
   - 如果文件不存在，记录警告并跳过
   - 提供有用的错误提示

## 总结

`vlm_dataset_loader.py` 现在完全支持全模态数据处理：

1. ✅ 支持文本、图像、音频、视频四种模态
2. ✅ 自动检测目录中的多模态文件
3. ✅ 从 JSON/JSONL 文件加载全模态数据
4. ✅ 统一的路径解析和验证
5. ✅ 详细的统计信息和日志
6. ✅ 完善的错误处理

这使得它能够处理 Qwen3-Omni-Moe 等全模态模型的所有校准数据需求。
