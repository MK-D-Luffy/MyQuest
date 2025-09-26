import torch
from torch import nn
from typing import Optional
from dataclasses import dataclass

from transformers.models.mamba.modeling_mamba import (
    MambaModel,
    MambaConfig,
    MambaBlock,
    MambaCache,
    MambaRMSNorm
)

def create_mamba_config(hidden_size: int, num_layers: int) -> MambaConfig:
    """创建默认的Mamba配置"""
    return MambaConfig(
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,  # 默认expansion ratio为2
        state_size=128,  # 默认state size
        conv_kernel=4,  # 默认卷积核大小
        time_step_rank="auto",
        time_step_scale=1.0,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_init_scheme="random",
        time_step_floor=1e-4,
        use_conv_bias=True,
        use_bias=True,
        residual_in_fp32=False,
        layer_norm_epsilon=1e-5,
    )

class MambaBase(nn.Module):
    """基类，包含MambaEncoder和MambaDecoder的公共逻辑"""
    
    def __init__(self, config: MambaConfig, num_layers: int, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([MambaBlock(config, layer_idx=i) for i in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm if norm is not None else MambaRMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def _initialize_cache(self, input_tensor: torch.Tensor, use_cache: bool) -> Optional[MambaCache]:
        """初始化缓存"""
        if use_cache:
            cache_params = MambaCache(
                self.layers[0].config,
                input_tensor.size(0),
                dtype=input_tensor.dtype,
                device=input_tensor.device
            )
            cache_position = torch.arange(0, self.layers[0].config.conv_kernel, device=input_tensor.device)
            return cache_params, cache_position
        return None, None

    def _forward_layers(self, input_tensor: torch.Tensor, cache_params: Optional[MambaCache], cache_position: Optional[torch.Tensor]) -> torch.Tensor:
        """通过所有层进行计算"""
        for layer in self.layers:
            input_tensor = layer(input_tensor, cache_params=cache_params, cache_position=cache_position)
        return input_tensor

# class MambaEncoder(MambaBase):
#     """MambaEncoder是一个类似于TransformerEncoder的结构,但使用MambaBlock作为核心组件"""
    
#     @staticmethod
#     def build(hidden_size: int, num_layers: int) -> "MambaEncoder":
#         """便捷的构建方法"""
#         config = create_mamba_config(hidden_size, num_layers)
#         return MambaEncoder(config, num_layers)

#     def forward(
#         self,
#         src: torch.Tensor,
#         mask: Optional[torch.Tensor] = None,
#         src_key_padding_mask: Optional[torch.Tensor] = None,
#         is_causal: bool = False,
#         use_cache: bool = True,
#     ) -> torch.Tensor:
#         cache_params, cache_position = self._initialize_cache(src, use_cache)
#         output = self._forward_layers(src, cache_params, cache_position)
#         return self.norm(output)

class MambaEncoder(MambaBase):
    """MambaEncoder类似于TransformerEncoder的结构,但使用MambaBlock作为核心组件"""

    @staticmethod
    def build(hidden_size: int, num_layers: int, config: Optional[MambaConfig] = None) -> "MambaEncoder":
        """便捷的构建方法，支持传入自定义配置"""
        if config is None:
            # 如果未指定配置，使用默认配置
            config = create_mamba_config(hidden_size, num_layers)
        model = MambaEncoder(config, num_layers)
        model.apply(MambaEncoder._initialize_weights)  # 调用初始化方法
        return model

    @staticmethod
    def create_lowlevel_config(hidden_size: int, num_layers: int) -> MambaConfig:
        """生成lowlevel任务专用配置"""
        return MambaConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            intermediate_size=hidden_size * 2,
            state_size=64,  # 低层任务可能使用较小的state size
            conv_kernel=2,  # 更小的卷积核
            time_step_rank="auto",
            time_step_scale=0.5,  # 较小的时间步扩展
            time_step_min=0.0001,
            time_step_max=0.01,
            time_step_init_scheme="random",
            time_step_floor=1e-5,
            use_conv_bias=True,
            use_bias=True,
            residual_in_fp32=False,
            layer_norm_epsilon=1e-5,
        )

    @staticmethod
    def create_highlevel_config(hidden_size: int, num_layers: int) -> MambaConfig:
        """生成highlevel任务专用配置"""
        return MambaConfig(
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            intermediate_size=hidden_size * 2,  # 更大的扩展比例
            state_size=256,  # 高层任务可能使用更大的state size
            conv_kernel=4,  # 更大的卷积核
            time_step_rank="auto",
            time_step_scale=1.0,  # 默认扩展比例
            time_step_min=0.001,
            time_step_max=0.1,
            time_step_init_scheme="zeros",
            time_step_floor=1e-4,
            use_conv_bias=True,
            use_bias=True,
            residual_in_fp32=False,
            layer_norm_epsilon=1e-5,
        )

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        use_cache: bool = True,
    ) -> torch.Tensor:
        cache_params, cache_position = self._initialize_cache(src, use_cache)
        output = self._forward_layers(src, cache_params, cache_position)
        return self.norm(output)

    @staticmethod
    def _initialize_weights(module):
        """为缺失参数的层进行初始化"""
        if isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Conv1d):
            nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


class MambaDecoder(MambaBase):
    """MambaDecoder是一个类似于TransformerDecoder的结构,但使用MambaBlock作为核心组件"""
    
    @staticmethod
    def build(hidden_size: int, num_layers: int) -> "MambaDecoder":
        """便捷的构建方法"""
        config = create_mamba_config(hidden_size, num_layers)
        return MambaDecoder(config, num_layers)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        tgt_is_causal: bool = False,
        memory_is_causal: bool = False,
        use_cache: bool = True,
    ) -> torch.Tensor:
        cache_params, cache_position = self._initialize_cache(tgt, use_cache)

        # 将memory拼接到输入中,让mamba可以同时处理tgt和memory
        combined_input = torch.cat([memory, tgt], dim=1)

        # 通过所有层进行计算
        output = self._forward_layers(combined_input, cache_params, cache_position)

        # 只取tgt部分的输出
        output = output[:, memory.size(1):]

        return self.norm(output)
