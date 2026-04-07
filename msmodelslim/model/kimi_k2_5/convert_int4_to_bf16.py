import os
import gc
import json
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from glob import glob
from typing import Dict, List, Union, Literal

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from tqdm import tqdm

try:
    import numpy as np
except ImportError:
    np = None

from msmodelslim.utils.logging import get_logger
from msmodelslim.utils.security import get_valid_read_path, MAX_READ_FILE_SIZE_32G, json_safe_load


npu_available = False
try:
    __import__("torch_npu")
except ImportError:
    pass
else:
    npu_available = True

def get_device():
    """
    Get the best available device for tensor operations.
    Priority: NPU > CUDA > CPU
    
    Returns:
        torch.device: The selected device
    """
    if npu_available:
        return torch.device("npu")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

#from kernel import weight_dequant
def _unpack_from_int32_torch(
    value: torch.Tensor,
    num_bits: int,
    shape: torch.Size,
    packed_dim: Union[Literal[0], Literal[1]] = 1,
) -> torch.Tensor:
    """
    Unpacks a tensor of packed int32 weights into individual int8s, maintaining the
    original bit range.

    Return tensors in int8

    :param value: tensor to upack
    :param num_bits: number of bits to unpack each data point into
    :param shape: shape to unpack into, used to remove padding
    :returns: unpacked int8 tensor
    """
    if value.dtype is not torch.int32:
        raise ValueError(
            f"Expected {torch.int32} but got {value.dtype}, Aborting unpack."
        )

    if num_bits > 8:
        raise ValueError("Unpacking is only supported for less than 8 bits")

    pack_factor = 32 // num_bits

    # unpack
    mask = (1 << num_bits) - 1

    # 与 convert_ori 相同的逐槽位解包，避免构造 [M, K, pack_factor] 大临时张量导致峰值内存与额外拷贝
    if packed_dim == 1:
        unpacked = torch.zeros(
            (value.shape[0], value.shape[1] * pack_factor),
            device=value.device,
            dtype=torch.int32,
        )
        for i in range(pack_factor):
            unpacked[:, i::pack_factor] = (value >> (num_bits * i)) & mask

        # remove padding
        original_row_size = int(shape[1])
        unpacked = unpacked[:, :original_row_size]
    else:
        unpacked = torch.zeros(
            (value.shape[0] * pack_factor, value.shape[1]),
            device=value.device,
            dtype=torch.int32,
        )
        for i in range(pack_factor):
            unpacked[i::pack_factor, :] = (value >> (num_bits * i)) & mask

        # remove padding
        original_row_size = int(shape[0])
        unpacked = unpacked[:original_row_size, :]

    offset = 1 << (num_bits - 1)
    return (unpacked - offset).to(torch.int8)


def _unpack_from_int32_numpy(
    value: torch.Tensor,
    num_bits: int,
    shape: torch.Size,
    packed_dim: Union[Literal[0], Literal[1]] = 1,
) -> torch.Tensor:
    if np is None:
        return _unpack_from_int32_torch(value, num_bits, shape, packed_dim)

    if value.dtype is not torch.int32:
        raise ValueError(f"Expected {torch.int32} but got {value.dtype}, Aborting unpack.")
    if num_bits > 8:
        raise ValueError("Unpacking is only supported for less than 8 bits")

    pack_factor = 32 // num_bits
    mask = (1 << num_bits) - 1

    value_np = value.detach().cpu().numpy().astype(np.int32, copy=False)
    shifts = (np.arange(pack_factor, dtype=np.int32) * num_bits).reshape(1, 1, -1)

    if packed_dim == 1:
        unpacked = ((value_np[:, :, None] >> shifts) & mask).reshape(value_np.shape[0], value_np.shape[1] * pack_factor)
        original_row_size = int(shape[1])
        unpacked = unpacked[:, :original_row_size]
    else:
        unpacked = ((value_np[:, None, :] >> shifts.transpose(0, 2, 1)) & mask).reshape(value_np.shape[0] * pack_factor, value_np.shape[1])
        original_row_size = int(shape[0])
        unpacked = unpacked[:original_row_size, :]

    offset = 1 << (num_bits - 1)
    unpacked = (unpacked - offset).astype(np.int8, copy=False)
    return torch.from_numpy(unpacked)


def unpack_from_int32(
    value: torch.Tensor,
    num_bits: int,
    shape: torch.Size,
    packed_dim: Union[Literal[0], Literal[1]] = 1,
) -> torch.Tensor:
    # 固定最优实现：numpy
    return _unpack_from_int32_numpy(value, num_bits, shape, packed_dim)


def weight_dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Dequantizes the given weight tensor using the provided scale tensor for per-group quantization.
    The scale tensor is applied along the second dimension (columns) with the specified group size.

    Args:
        weight (torch.Tensor): The quantized weight tensor of shape (M, N).
        scale (torch.Tensor): The scale tensor of shape (M, N // group_size).

    Returns:
        torch.Tensor: The dequantized weight tensor of the same shape as `weight`, converted to the default dtype.

    Raises:
        AssertionError: If `scale` dimensions do not align with `weight` shape after grouping.
    """
    m, n = weight.shape
    scale_m, scale_n = scale.shape
    assert n % scale_n == 0, f"N ({n}) is not divisible by K ({scale_n})"
    assert scale_m == m, f"Mismatch in scale rows ({scale_m}) and weight rows ({m})."

    group_size = n // scale_n

    weight_f32 = weight.to(torch.float32)
    scale_f32 = scale.to(torch.float32)

    # 固定最优实现：reshape 成组后广播相乘
    dequantized_weight = (weight_f32.reshape(m, scale_n, group_size) * scale_f32.unsqueeze(-1)).reshape(m, n)

    return dequantized_weight.to(torch.get_default_dtype())

@lru_cache(maxsize=1)
def get_int4_weight_map(model_path: str):
    model_index_path = os.path.join(model_path, "model.safetensors.index.json")
    model_index = json_safe_load(model_index_path)
    weight_map = model_index["weight_map"]
    weight_map = {k[:-len(".weight_packed")]: v for k, v in weight_map.items() if k.endswith(".weight_packed")}
    return weight_map


@lru_cache(maxsize=16)
def _load_int4_file_state_dict(model_path: str,
                               file_name: str) -> Dict[str, torch.Tensor]:
    file_path = os.path.join(model_path, file_name)
    file_path = get_valid_read_path(file_path, "safetensors", size_max=MAX_READ_FILE_SIZE_32G)

    # 与 convert_ori 一致：缓存粒度按文件，而不是按文件+tensor 子集。
    # 这样同一 safetensors 文件只需 load 一次，避免重复 IO 与反序列化开销。
    return load_file(file_path, device="cpu")


def auto_convert_module_int4_to_bf16(name: str, module: nn.Module, model_path: str):
    weight_map = get_int4_weight_map(model_path)

    if not weight_map:
        return

    try:
        sub_weight_map = {
            sub_name: weight_map[sub_name]
            for sub_name, _ in module.named_modules(prefix=name)
            if sub_name in weight_map
        }
        convert_module_int4_to_bf16(name, module, model_path, weight_map=sub_weight_map)
    except KeyError:
        get_logger().warning("Safetensors files not match index.json, please check whether model is of bf16.")
        get_logger().warning("Skip int4 to bf16.")


def _set_submodule(root_module: nn.Module, full_name: str, new_module: nn.Module, root_name: str):
    relative_name = full_name[len(root_name) + 1:] if root_name else full_name
    if not relative_name:
        raise ValueError("Cannot replace root module directly.")

    parts = relative_name.split(".")
    parent = root_module.get_submodule(".".join(parts[:-1])) if len(parts) > 1 else root_module
    setattr(parent, parts[-1], new_module)


@torch.no_grad()
def convert_module_int4_to_bf16(name: str,
                                module: nn.Module,
                                model_path: str,
                                weight_map: Dict[str, str]):
    # 预先收集本模块内需要转换的子模块，避免重复遍历
    target_sub_modules = {
        sub_name: sub_module
        for sub_name, sub_module in module.named_modules(prefix=name)
        if sub_name in weight_map
    }

    # 按 safetensors 文件分组：每个文件只读取一次
    file_to_sub_names: Dict[str, List[str]] = defaultdict(list)
    for sub_name in target_sub_modules:
        file_to_sub_names[weight_map[sub_name]].append(sub_name)

    with tqdm(total=len(target_sub_modules), desc="int4 to bf16") as bar:
        for file_name, sub_names in file_to_sub_names.items():
            file_state = _load_int4_file_state_dict(model_path, file_name)

            for sub_name in sub_names:
                sub_module = target_sub_modules[sub_name]
                packed_weight = file_state[f"{sub_name}.weight_packed"]
                scale = file_state[f"{sub_name}.weight_scale"]
                shape = file_state[f"{sub_name}.weight_shape"]

                unpacked_weight = unpack_from_int32(
                    packed_weight if packed_weight.dtype is torch.int32 else packed_weight.to(torch.int32),
                    num_bits=4,
                    shape=shape,
                    packed_dim=1,
                )
                dequant_weight = weight_dequant(unpacked_weight, scale)

                # 仅对 CompressedLinear 做类型替换；普通 Linear 直接覆盖权重，避免重复创建模块带来的额外开销
                if sub_module.__class__.__name__ == "CompressedLinear":
                    bias_data = None
                    if getattr(sub_module, "bias", None) is not None:
                        bias_data = sub_module.bias.detach().to(torch.get_default_dtype())

                    new_linear = nn.Linear(
                        in_features=sub_module.in_features,
                        out_features=sub_module.out_features,
                        bias=bias_data is not None,
                        device=dequant_weight.device,
                        dtype=torch.get_default_dtype(),
                    )
                    new_linear.weight.data.copy_(dequant_weight)
                    if bias_data is not None:
                        new_linear.bias.data.copy_(bias_data)
                    new_linear.eval()

                    _set_submodule(module, sub_name, new_linear, name)
                else:
                    target_weight = sub_module.weight
                    sub_module.weight[:] = dequant_weight.to(target_weight.device, dtype=target_weight.dtype)

                # 及时释放中间张量，降低峰值内存占用
                del packed_weight, scale, shape, unpacked_weight, dequant_weight
                if "bias_data" in locals():
                    del bias_data
                if "new_linear" in locals():
                    del new_linear

                bar.update(1)

            # 文件维度处理完成后释放文件 state，避免跨层保留大字典
            del file_state
            gc.collect()
            if npu_available:
                try:
                    torch.npu.empty_cache()
                except Exception:
                    pass

    # 层处理完后清理缓存，避免下一层累计占用内存
    _load_int4_file_state_dict.cache_clear()


def main(int4_path, bf16_path):
    """
    Converts INT4 weights to BF16 and saves the converted weights.

    This function reads INT4 weights from the specified directory, converts them to BF16,
    and saves the converted weights to another specified directory. It also updates the 
    model index file to reflect the changes.

    Args:
    int4_path (str): The path to the directory containing the INT4 weights and model index file.
    bf16_path (str): The path to the directory where the converted BF16 weights will be saved.

    Raises:
    KeyError: If a required scale tensor is missing for a weight.

    Notes:
    - The function assumes that the INT4 weights are stored in safetensor files.
    - The function caches loaded safetensor files to optimize memory usage.
    - The function updates the model index file to remove references to scale tensors.
    """
    torch.set_default_dtype(torch.bfloat16)
    os.makedirs(bf16_path, exist_ok=True)
    
    # Get the best available device
    device = get_device()
    print(f"Using device: {device}")
    
    model_index_file = os.path.join(int4_path, "model.safetensors.index.json")
    with open(model_index_file, "r") as f:
        model_index = json.load(f)
    weight_map = model_index["weight_map"]

    # Cache for loaded safetensor files
    loaded_files = {}
    int4_weight_names = []

    # Helper function to get tensor from the correct file
    def get_tensor(tensor_name):
        """
        Retrieves a tensor from the cached safetensor files or loads it from disk if not cached.

        Args:
            tensor_name (str): The name of the tensor to retrieve.

        Returns:
            torch.Tensor: The retrieved tensor.

        Raises:
            KeyError: If the tensor does not exist in the safetensor file.
        """
        file_name = weight_map[tensor_name]
        if file_name not in loaded_files:
            file_path = os.path.join(int4_path, file_name)
            loaded_files[file_name] = load_file(file_path, device="cpu")
        return loaded_files[file_name][tensor_name]

    safetensor_files = list(glob(os.path.join(int4_path, "*.safetensors")))
    safetensor_files.sort()
    for safetensor_file in tqdm(safetensor_files):
        file_name = os.path.basename(safetensor_file)
        current_state_dict = load_file(safetensor_file, device="cpu")
        loaded_files[file_name] = current_state_dict

        new_state_dict = {}
        for weight_name, weight in current_state_dict.items():
            if weight_name.endswith(".weight_scale") or weight_name.endswith(".weight_shape"):
                continue
            elif weight_name.endswith(".weight_packed") and weight.dtype == torch.int32:
                # INT4 weight processing
                # Extract base name by removing ".weight_packed" suffix
                base_name = weight_name[:-len(".weight_packed")]
                scale_name = f"{base_name}.weight_scale"
                shape_name = f"{base_name}.weight_shape"
                try:
                    # Get scale and shape from the correct file
                    scale = get_tensor(scale_name)
                    original_shape = get_tensor(shape_name)
                    int4_weight_names.append(weight_name)
                    
                    # Move tensors to the selected device for processing
                    weight = weight.to(device)
                    scale = scale.to(device)
                    
                    # Unpack and dequantize the INT4 weight
                    unpacked_weight = unpack_from_int32(weight, num_bits=4, shape=original_shape, packed_dim=1)
                    dequantized_weight = weight_dequant(unpacked_weight, scale)
                    
                    # Move back to CPU for saving and rename to .weight
                    new_weight_name = f"{base_name}.weight"
                    new_state_dict[new_weight_name] = dequantized_weight.cpu()
                except KeyError:
                    print(f"Warning: Missing scale or shape tensor for {weight_name}, skipping conversion")
                    new_state_dict[weight_name] = weight
            else:
                new_state_dict[weight_name] = weight

        new_safetensor_file = os.path.join(bf16_path, file_name)
        save_file(new_state_dict, new_safetensor_file)

        # Memory management: keep only the 2 most recently used files
        if len(loaded_files) > 2:
            oldest_file = next(iter(loaded_files))
            del loaded_files[oldest_file]
            # torch.cuda.empty_cache()
    
    # Update model index
    new_model_index_file = os.path.join(bf16_path, "model.safetensors.index.json")
    for weight_name in int4_weight_names:
        # Extract base name by removing ".weight_packed" suffix
        base_name = weight_name[:-len(".weight_packed")]
        scale_name = f"{base_name}.weight_scale"
        shape_name = f"{base_name}.weight_shape"
        new_weight_name = f"{base_name}.weight"
        
        # Remove scale and shape tensors from weight_map
        if scale_name in weight_map:
            weight_map.pop(scale_name)
        if shape_name in weight_map:
            weight_map.pop(shape_name)
        
        # Update the weight name from .weight_packed to .weight
        if weight_name in weight_map:
            weight_map[new_weight_name] = weight_map[weight_name]
            weight_map.pop(weight_name)
    
    with open(new_model_index_file, "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input-int4-hf-path", type=str, required=True)
    parser.add_argument("--output-bf16-hf-path", type=str, required=True)
    args = parser.parse_args()
    main(args.input_int4_hf_path, args.output_bf16_hf_path)
