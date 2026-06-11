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

from enum import Enum

import torch
import torch.nn as nn
from msmodelslim.utils.exception import UnexpectedError, UnsupportedError, SchemaValidateError
from msmodelslim.processor.flat_quant.flat_quant_utils.utils import get_init_weight, get_inverse

TRANS_MATRIX_MAX_SIZE = 256


class DiagInitMode(Enum):
    """对角缩放矩阵的初始化方式枚举。"""
    SQ_STYLE = "sq_style"
    ONE_STYLE = "one_style"


class SingleTransMatrix(nn.Module):
    """基础变换矩阵类，支持左乘或右乘输入张量，用于实现可学习的线性变换。"""

    def __init__(self, size, direction="right"):
        super().__init__()
        self.size = size
        self._eval_mode = False
        self.direction = direction

    def __repr__(self):
        return f"{self.__class__.__name__}(eval_mode={self._eval_mode}, matrix.shape={self.size})"

    def get_matrix(self, inv_t=False):
        """获取当前变换矩阵（子类必须实现），支持返回逆转置用于反向变换。"""
        raise UnsupportedError("Subclasses must implement the `get_matrix` method.")

    def reparameterize(self):
        """重参数化：将可学习参数固化为固定缓冲区，释放动态参数以节省内存。"""
        raise UnsupportedError("Subclasses must implement the `reparameterize` method.")

    def to_eval_mode(self):
        """切换至评估模式：触发重参数化，冻结参数，提升推理效率。"""
        if not self._eval_mode:
            with torch.no_grad():
                self.reparameterize()
            self._eval_mode = True

    def forward(self, inp, inv_t=False):
        """对输入张量应用变换矩阵，支持左乘或右乘方向。"""
        if self.direction == "right":
            init_shape = inp.shape
            matrix = self.get_matrix(inv_t=inv_t).to(inp)
            inp = inp.reshape(-1, matrix.shape[0])
            output = inp @ matrix
            return output.reshape(init_shape)
        elif self.direction == "left":
            if self.size == 0:
                raise UnexpectedError("The dimension size for transformation cannot be zero.")
            init_shape = inp.shape
            matrix = self.get_matrix(inv_t=inv_t).T.to(inp)
            inp = inp.reshape(-1, self.size, init_shape[-1] // self.size)
            output = matrix @ inp
            return output.reshape(init_shape)
        else:
            raise SchemaValidateError(
                f"Invalid transformation direction: {self.direction}. "
                "Only 'left' or 'right' are supported."
            )

    def get_save_params(self):
        """返回需要保存的参数字典，用于模型序列化，默认返回方向对应的变换矩阵。"""
        return {self.direction + "_trans": self.get_matrix()}


class SVDSingleTransMatrix(SingleTransMatrix):
    """基于 SVD 分解的可学习变换矩阵：U @ diag(S) @ V^T，使用 Cayley 变换保证正交性。"""

    def __init__(self, size, direction="right"):
        super().__init__(size, direction)
        self.linear_u = nn.Linear(size, size, bias=False)
        self.linear_u.weight.data = get_init_weight(size).to(self.linear_u.weight)
        self.linear_u = nn.utils.parametrizations.orthogonal(
            self.linear_u, orthogonal_map="cayley", use_trivialization=False
        )
        self.linear_v = nn.Linear(size, size, bias=False)
        self.linear_v.weight.data = get_init_weight(size).to(self.linear_v.weight)
        self.linear_v = nn.utils.parametrizations.orthogonal(
            self.linear_v, orthogonal_map="cayley", use_trivialization=False
        )
        self.linear_diag = torch.nn.Parameter(torch.ones(size), requires_grad=True)    
    def get_diag(self):
        """获取经过激活函数处理后的对角元素（即奇异值），确保为正数。"""
        return self.linear_diag
    
    def get_matrix(self, inv_t=False):
        """动态计算变换矩阵（训练模式）或从缓冲区读取（评估模式）。"""
        if not self._eval_mode:
            orthog_u = self.linear_u.weight.to(self.get_diag())
            orthog_v = self.linear_v.weight.to(self.get_diag())
            diag = self.get_diag()
            if inv_t:
                diag = 1 / diag  # 逆变换：对角取倒数
            return orthog_u @ torch.diag(diag) @ orthog_v.t()
        else:
            return self.matrix_inv_t if inv_t else self.matrix

    def reparameterize(self):
        """重参数化：将可学习参数固化为固定矩阵并释放动态参数，以节省内存。"""
        matrix = self.get_matrix()
        matrix_inv_t = self.get_matrix(inv_t=True)
        self.matrix = matrix
        self.matrix_inv_t = matrix_inv_t
        self._eval_mode = True
        del self.linear_u, self.linear_v, self.linear_diag


class InvSingleTransMatrix(SingleTransMatrix):
    """直接可学习的可逆变换矩阵：参数即为变换矩阵本身，适用于轻量级可逆变换。"""

    def __init__(self, size, direction="right", **kwargs):
        super().__init__(size, direction)
        trans_linear = nn.Linear(size, size, bias=False)
        trans_linear.weight.data = get_init_weight(size).to(trans_linear.weight)
        self.trans_linear = trans_linear

    def get_matrix(self, inv_t=False):
        """获取变换矩阵或其逆转置，支持逆变换操作。"""
        if not self._eval_mode:
            matrix = self.trans_linear.weight
            if inv_t:
                matrix = get_inverse(matrix).T
            return matrix
        else:
            return self.matrix_inv_t if inv_t else self.matrix

    def reparameterize(self):
        """重参数化：将可学习权重固化为缓冲区，并删除原参数。"""
        matrix = self.trans_linear.weight
        matrix_inv_t = get_inverse(matrix).T
        self.matrix = matrix
        self.matrix_inv_t = matrix_inv_t
        self._eval_mode = True
        del self.trans_linear


class DiagonalTransMatrix(nn.Module):
    """纯对角变换矩阵：仅对输入进行逐元素缩放，用于实现对角缩放因子。"""

    def __init__(self, size, init_para=None):
        super().__init__()
        self.size = size
        if init_para is None:
            self.diag_scale = torch.nn.Parameter(torch.ones(size), requires_grad=True)
        else:
            self.diag_scale = torch.nn.Parameter(init_para, requires_grad=True)

    def __repr__(self):
        return f"{self.__class__.__name__}(size={self.size})"

    def forward(self, inp, inv_t=False):
        """对输入张量进行逐元素缩放，支持逆变换（除法）。"""
        if self.diag_scale is None:
            return inp
        scale = self.diag_scale.to(inp)
        return inp / scale if inv_t else inp * scale

    def reparameterize(self):
        """评估模式下释放对角参数，避免内存占用。"""
        self.diag_scale = None

    def to_eval_mode(self):
        """切换至评估模式，触发参数释放。"""
        self.reparameterize()

    def get_save_params(self):
        """对角矩阵在评估模式下已释放参数，无需保存，返回空字典。"""
        return {}


class GeneralMatrixTrans(nn.Module):
    """通用矩阵变换模块：L @ diag_trans(X) @ R，组合左变换、对角缩放、右变换。"""

    def __init__(self, left_size, right_size, add_diag=False, diag_init_para=None, tran_type="svd"):
        super().__init__()
        TranMatrix = SVDSingleTransMatrix if tran_type == "svd" else InvSingleTransMatrix
        self.left_trans = TranMatrix(left_size, direction="left")
        self.right_trans = TranMatrix(right_size, direction="right")
        self.diag_trans = DiagonalTransMatrix(left_size * right_size, diag_init_para) if add_diag else None

    def forward(self, inp, inv_t=False):
        """按顺序应用变换：对角缩放 → 右乘 → 左乘，确保与量化流程一致。"""
        if self.diag_trans is not None:
            inp = self.diag_trans(inp, inv_t=inv_t)
        if self.right_trans is not None:
            inp = self.right_trans(inp, inv_t=inv_t)
        if self.left_trans is not None:
            inp = self.left_trans(inp, inv_t=inv_t)
        return inp

    def to_eval_mode(self):
        """统一切换所有子模块至评估模式，触发重参数化，用于推理前优化。"""
        self.left_trans.to_eval_mode()
        self.right_trans.to_eval_mode()
        if self.diag_trans is not None:
            self.diag_trans.to_eval_mode()

    def get_save_params(self):
        """返回需要保存的变换参数（左、右矩阵），支持模型回退模式。"""
        return {**self.left_trans.get_save_params(), **self.right_trans.get_save_params()}


class BlockDiagSingleTransMatrix(nn.Module):
    """分块对角变换矩阵：仅对角线上的块有值，其余位置为0。
    支持独立参数（每个块拥有自己的变换矩阵）或共享参数（所有块引用同一个变换矩阵）。
    每个对角块为 SVDSingleTransMatrix 或 InvSingleTransMatrix。
    训练模式下逐块应用变换以节省显存，评估模式下使用完整分块对角矩阵。
    """

    def __init__(self, block_size, num_blocks, direction="left", shared=False, tran_type="svd"):
        super().__init__()
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.total_size = block_size * num_blocks
        self.direction = direction
        self._eval_mode = False
        self.shared = shared

        TranMatrix = SVDSingleTransMatrix if tran_type == "svd" else InvSingleTransMatrix

        if shared:
            self.block = TranMatrix(block_size, direction=direction)
        else:
            self.blocks = nn.ModuleList([
                TranMatrix(block_size, direction=direction)
                for _ in range(num_blocks)
            ])

    def __repr__(self):
        return (f"{self.__class__.__name__}(eval_mode={self._eval_mode}, "
                f"block_size={self.block_size}, num_blocks={self.num_blocks}, "
                f"shared={self.shared}, direction={self.direction})")

    def _get_block(self, idx):
        """获取第 idx 个对角块的变换矩阵模块。"""
        if self.shared:
            return self.block
        return self.blocks[idx]

    def get_matrix(self, inv_t=False):
        """构建完整的分块对角矩阵。评估模式下从缓冲区读取，训练模式下动态计算。"""
        if self._eval_mode:
            return self.matrix_inv_t if inv_t else self.matrix
        block_matrices = [self._get_block(i).get_matrix(inv_t=inv_t) for i in range(self.num_blocks)]
        return torch.block_diag(*block_matrices)

    def forward(self, inp, inv_t=False):
        """对输入张量应用分块对角变换。训练模式下逐块应用以节省显存，评估模式下使用完整矩阵。"""
        if self._eval_mode:
            matrix = self.matrix_inv_t if inv_t else self.matrix
            if self.direction == "right":
                init_shape = inp.shape
                matrix = matrix.to(inp)
                inp = inp.reshape(-1, matrix.shape[0])
                return (inp @ matrix.to(inp)).reshape(init_shape)
            elif self.direction == "left":
                init_shape = inp.shape
                matrix = matrix.T.to(inp)
                inp = inp.reshape(-1, self.total_size, init_shape[-1] // self.total_size)
                return (matrix.T.to(inp) @ inp).reshape(init_shape)
            else:
                raise SchemaValidateError(
                    f"Invalid transformation direction: {self.direction}. "
                    "Only 'left' or 'right' are supported."
                )

        # 训练模式：逐块应用变换，避免构建完整分块对角矩阵
        init_shape = inp.shape

        if self.direction == "left":
            right_dim = init_shape[-1] // self.total_size
            inp_reshaped = inp.reshape(-1, self.num_blocks, self.block_size, right_dim)
            outputs = []
            for i in range(self.num_blocks):
                block_matrix = self._get_block(i).get_matrix(inv_t=inv_t).T.to(inp)
                outputs.append(block_matrix @ inp_reshaped[:, i])
            return torch.stack(outputs, dim=1).reshape(init_shape)

        elif self.direction == "right":
            inp_reshaped = inp.reshape(-1, self.num_blocks, self.block_size)
            outputs = []
            for i in range(self.num_blocks):
                block_matrix = self._get_block(i).get_matrix(inv_t=inv_t).to(inp)
                outputs.append(inp_reshaped[:, i] @ block_matrix)
            return torch.stack(outputs, dim=1).reshape(init_shape)

        else:
            raise SchemaValidateError(
                f"Invalid transformation direction: {self.direction}. "
                "Only 'left' or 'right' are supported."
            )

    def reparameterize(self):
        """重参数化：将可学习参数固化为固定分块对角矩阵缓冲区，释放动态参数以节省内存。"""
        self.matrix = self.get_matrix()
        self.matrix_inv_t = self.get_matrix(inv_t=True)
        if self.shared:
            del self.block
        else:
            del self.blocks
        self._eval_mode = True

    def to_eval_mode(self):
        """切换至评估模式：触发重参数化，冻结参数，提升推理效率。"""
        if not self._eval_mode:
            with torch.no_grad():
                self.reparameterize()
            self._eval_mode = True

    def get_save_params(self):
        """返回需要保存的参数字典，用于模型序列化。"""
        return {self.direction + "_trans": self.get_matrix()}


class BlockDiagGeneralMatrixTrans(nn.Module):
    """分块对角通用矩阵变换：左矩阵为分块对角变换，右矩阵为常规变换，
    组合形式为 L_block_diag @ diag_trans(X) @ R。
    适用于 LinearLinearPair 在 TP 行并行切分场景下的变换，
    每个 TP 卡可独立应用对应的对角块，无需跨卡通信。
    """

    def __init__(self, left_block_size, num_blocks, right_size,
                 shared_left=False, add_diag=False, diag_init_para=None,
                 tran_type="svd"):
        super().__init__()
        self.left_trans = BlockDiagSingleTransMatrix(
            block_size=left_block_size,
            num_blocks=num_blocks,
            direction="left",
            shared=shared_left,
            tran_type=tran_type,
        )
        TranMatrix = SVDSingleTransMatrix if tran_type == "svd" else InvSingleTransMatrix
        self.right_trans = TranMatrix(right_size, direction="right")
        self.diag_trans = DiagonalTransMatrix(
            left_block_size * num_blocks * right_size, diag_init_para
        ) if add_diag else None

    def forward(self, inp, inv_t=False):
        """按顺序应用变换：对角缩放 → 右乘 → 分块对角左乘。"""
        if self.diag_trans is not None:
            inp = self.diag_trans(inp, inv_t=inv_t)
        if self.right_trans is not None:
            inp = self.right_trans(inp, inv_t=inv_t)
        if self.left_trans is not None:
            inp = self.left_trans(inp, inv_t=inv_t)
        return inp

    def to_eval_mode(self):
        """统一切换所有子模块至评估模式，触发重参数化。"""
        self.left_trans.to_eval_mode()
        self.right_trans.to_eval_mode()
        if self.diag_trans is not None:
            self.diag_trans.to_eval_mode()

    def get_save_params(self):
        """返回需要保存的变换参数（左、右矩阵），支持模型回退模式。"""
        return {**self.left_trans.get_save_params(), **self.right_trans.get_save_params()}


class BroadcastMatrixTrans(nn.Module):
    """
    专门用于 GQA 场景下 o_proj 输入端的变换适配。
    它不包含独立参数，而是直接引用 v_proj 侧的 GeneralMatrixTrans (或 BlockDiagGeneralMatrixTrans)，
    并根据 query_heads 和 kv_heads 的比例关系进行前向逆变换。
    """
    def __init__(self, base_trans: nn.Module, num_attention_heads: int, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.base_trans = base_trans  # 引用 v_proj 的变换模块
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.group_ratio = num_attention_heads // num_kv_heads  # 组内广播倍数（如 64 // 8 = 8）

    def forward(self, inp, inv_t=False):
        # Reshape into [*, num_kv_heads, group_ratio, head_dim]
        init_shape = inp.shape
        inp_reshaped = inp.reshape(*init_shape[:-1], self.num_kv_heads, self.group_ratio, self.head_dim)

        # Move group_ratio axis to the front as batch dimension: [group_ratio, *, num_kv_heads, head_dim]
        dims = list(range(inp_reshaped.dim()))
        group_ratio_axis = dims.pop(-2)
        permute_dims = [group_ratio_axis] + dims
        inp_permuted = inp_reshaped.permute(*permute_dims)

        # Merge num_kv_heads and head_dim to align with base_trans input: [group_ratio, *, num_kv_heads * head_dim]
        inp_trans_input = inp_permuted.reshape(*inp_permuted.shape[:-2], self.num_kv_heads * self.head_dim)

        out_trans = self.base_trans(inp_trans_input, inv_t=inv_t)

        # Split back: [group_ratio, *, num_kv_heads, head_dim]
        out_permuted = out_trans.reshape(*out_trans.shape[:-1], self.num_kv_heads, self.head_dim)

        # Restore original axis order: [*, num_kv_heads, group_ratio, head_dim]
        inv_dims = list(range(out_permuted.dim()))
        group_ratio_axis = inv_dims.pop(0)
        inv_dims.insert(-1, group_ratio_axis)
        out_reshaped = out_permuted.permute(*inv_dims)

        return out_reshaped.reshape(init_shape)

    def to_eval_mode(self):
        pass

    def get_save_params(self):
        return {}