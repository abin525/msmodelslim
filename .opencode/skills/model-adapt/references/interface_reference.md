# 接口参考文档

本文档详细说明msModelSlim模型适配器中所有可用的接口及其方法。

## 基础接口

### IModel

**位置**: `msmodelslim/model/interface.py`

所有模型适配器的最基础接口，定义了模型的基本属性。

```python
class IModel:
    @property
    def model_type(self) -> str
    
    @property
    def model_path(self) -> Path
    
    @property
    def trust_remote_code(self) -> bool
```

## 量化流程接口

### ModelSlimPipelineInterfaceV1

**位置**: `msmodelslim/core/runner/pipeline_interface.py`

V1版本量化服务的核心接口，**必须实现**。

```python
class PipelineInterface(IModel):
    @abstractmethod
    def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]:
        """
        将校准数据集转换为模型可直接使用的输入格式。
        返回: List[Any] - 可以直接传递给model(*data)或model(**data)的数据列表
        """
    
    @abstractmethod
    def init_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module:
        """
        初始化模型到指定设备。
        对于大模型，可以只加载部分模型。
        """
    
    @abstractmethod
    def generate_model_visit(self, model: nn.Module) -> Generator[ProcessRequest, Any, None]:
        """
        定义模型分段访问方式，用于逐层量化。
        生成ProcessRequest的生成器，每个Request对应一个模型模块。
        注意：yield的顺序必须与generate_model_forward一致。
        """
    
    @abstractmethod
    def generate_model_forward(self, model: nn.Module, inputs: Any) -> Generator[ProcessRequest, Any, None]:
        """
        定义模型前向分段方式，用于逐层校准。
        生成ProcessRequest的生成器，每个Request包含模块前向输入。
        注意：yield的顺序必须与generate_model_visit一致。
        """
    
    @abstractmethod
    def enable_kv_cache(self, model: nn.Module, need_kv_cache: bool) -> None:
        """
        启用/禁用KV Cache。
        校准时通常不需要KV Cache，禁用可减少内存占用。
        """
```

### ModelSlimPipelineInterfaceV0

**位置**: `msmodelslim/core/quant_service/modelslim_v0/pipeline_interface.py`

V0版本量化服务接口，向后兼容。

```python
def load_model(self, device: DeviceType = DeviceType.NPU) -> nn.Module
def handle_dataset(self, dataset: Any, device: DeviceType = DeviceType.NPU) -> List[Any]
```

## 模型信息接口

### ModelInfoInterface

**位置**: `msmodelslim/app/naive_quantization/model_info_interface.py` 和 `msmodelslim/app/auto_tuning/model_info_interface.py`

用于获取模型基本信息。

```python
def get_model_type(self) -> str
def get_model_pedigree(self) -> str
def get_head_dim(self) -> int
def get_num_key_value_groups(self) -> int
def get_num_key_value_heads(self) -> int
def get_hidden_dim(self) -> int
def get_num_attention_heads(self) -> int
def get_lm_head(self) -> str
def get_pre_head_layernorm(self) -> str
def get_embedding(self) -> str
```

## 平滑量化接口

### SmoothQuantInterface

**位置**: `msmodelslim/processor/anti_outlier/smooth_quant/interface.py`

用于SmoothQuant离群值抑制算法。

```python
def get_adapter_config_for_subgraph(self) -> List[AdapterConfig]:
    """
    返回子图适配配置列表，定义Norm-Linear、OV、Up-Down等映射关系。
    
    返回的AdapterConfig包含:
    - subgraph_type: "norm-linear", "ov", "up-down"
    - mapping: MappingConfig(source, targets)
    - extra_config: 额外配置参数
    """

def get_layer_wise_norm_liner_pair(self, decoder_module: nn.Module) -> Dict:
    """返回层内的Norm-Linear对"""

def get_layer_wise_ov_pair(self, decoder_module: nn.Module) -> Dict:
    """返回层内的OV对（V投影到输出投影）"""

def get_layer_wise_up_down_pair(self, decoder_module: nn.Module) -> Dict:
    """返回层内的Up-Down对（MLP上投影到下投影）"""
```

### KVSmoothFusedInterface

**位置**: `msmodelslim/processor/kv_smooth/__init__.py`

用于KV Cache量化时的平滑处理。

```python
def get_kvcache_smooth_fused_subgraph(self) -> List[KVSmoothFusedUnit]:
    """
    返回KV Cache平滑融合子图配置。
    
    KVSmoothFusedUnit包含:
    - attention_name: 注意力层名称
    - layer_idx: 层索引
    - fused_from_query_states_name: Query状态来源
    - fused_from_key_states_name: Key状态来源
    - fused_type: 融合类型 (StateViaRopeToNorm/StateViaRopeToLinear/StateViaLinear)
    """
```

### IterSmoothInterface

**位置**: `msmodelslim/processor/anti_outlier/iter_smooth/interface.py`

用于Iterative Smooth算法。

```python
# 通常只需继承接口，无需额外实现方法
# 系统会自动使用SmoothQuantInterface的配置
```

### FlexSmoothQuantInterface

**位置**: `msmodelslim/processor/anti_outlier/flex_smooth/interface.py`

用于Flex Smooth Quant算法。

```python
# 通常只需继承接口，无需额外实现方法
# 系统会自动使用SmoothQuantInterface的配置
```

## QuaRot旋转接口

### QuaRotInterface

**位置**: `msmodelslim/processor/quarot/__init__.py`

用于QuaRot基于旋转的离群值抑制。

```python
def get_ln_fuse_map(self) -> Tuple[Dict, Dict]:
    """
    返回LayerNorm融合映射。
    返回: (layernorm_map, extra_ln_linear_map)
    """

def get_rotate_map(self, block_size) -> Tuple[List, List]:
    """
    返回旋转映射配置。
    返回: (pre_run_rotations, rotation_pairs)
    """

def get_bake_names(self) -> Tuple[List, List]:
    """返回需要烘焙的权重名称"""
```

### LAOSOnlineRotationInterface

**位置**: `msmodelslim/processor/quarot/__init__.py`

用于LAOS在线旋转。

```python
# 通常与QuaRotInterface一起使用
```

### OnlineQuaRotInterface

**位置**: `msmodelslim/processor/quarot/__init__.py`

用于在线QuaRot（多模态模型）。

```python
def get_online_rotation_configs(self, model: Optional[nn.Module] = None):
    """返回在线旋转配置"""
```

## FA3量化接口

### FA3QuantAdapterInterface

**位置**: `msmodelslim/processor/quant/fa3/interface.py`

用于Flash Attention 3激活量化。

```python
def inject_fa3_placeholders(self, root_name: str, root_module: nn.Module, should_inject: Callable) -> None:
    """
    注入FA3量化占位符。
    
    Args:
        root_name: 根模块名称
        root_module: 根模块
        should_inject: 判断是否注入的回调函数
    """
```

## 保存接口

### AscendV1SaveInterface

**位置**: `msmodelslim/core/quant_service/modelslim_v1/save/interface.py`

用于AscendV1格式保存。

```python
def ascendv1_save_postprocess(self, model: nn.Module, save_directory: str) -> None:
    """
    保存后的后处理。
    可用于修改保存的权重格式、添加元数据等。
    """

def get_state_dict(self, module: nn.Module, prefix: str = "") -> Dict:
    """获取模块状态字典"""

def get_weight_map(self) -> Dict:
    """返回权重映射配置"""
```

### AscendV1GlobalModelDtypeInterface

**位置**: `msmodelslim/model/interface_hub.py`

用于全局模型数据类型。

```python
def get_global_model_torch_dtype(self) -> torch.dtype:
    """
    返回全局模型的torch数据类型。
    从config.torch_dtype自动推断。
    """
```

## 多模态接口

### MultimodalSDPipelineInterface

**位置**: `msmodelslim/core/quant_service/multimodal_sd_v1/pipeline_interface.py`

用于多模态Stable Diffusion模型（图像/视频生成）。

```python
def set_model_args(self, override_model_config: object) -> None:
    """设置模型参数"""

def run_calib_inference(self):
    """运行校准推理"""

def apply_quantization(self, process_model_func):
    """应用量化"""
```

## FlatQuant接口

### FlatQuantInterface

**位置**: `msmodelslim/processor/flat_quant/__init__.py`

用于FlatQuant算法。

```python
def get_flatquant_subgraph(self) -> List[Dict[str, object]]:
    """
    返回FlatQuant子图配置。
    
    配置包含结构对:
    - AttnNormLinearPair: 注意力Norm-Linear对
    - AttnLinearLinearPair: 注意力Linear-Linear对
    - MLPNormLinearPair: MLP Norm-Linear对
    - MLPLinearLinearPair: MLP Linear-Linear对
    """
```

## 接口继承组合建议

### 基础W8A8量化

```python
class MyModelAdapter(TransformersModel,
                      ModelSlimPipelineInterfaceV1):
    pass
```

### 支持SmoothQuant

```python
class MyModelAdapter(TransformersModel,
                      ModelSlimPipelineInterfaceV1,
                      SmoothQuantInterface):
    pass
```

### 完整功能（Qwen3示例）

```python
class Qwen3ModelAdapter(TransformersModel,
                        ModelInfoInterface,
                        ModelSlimPipelineInterfaceV0,
                        ModelSlimPipelineInterfaceV1,
                        AnalyzePipelineInterface,
                        KVSmoothFusedInterface,
                        SmoothQuantInterface,
                        IterSmoothInterface,
                        FlexSmoothQuantInterface,
                        QuaRotInterface,
                        LAOSOnlineRotationInterface,
                        FlatQuantInterface):
    pass
```
