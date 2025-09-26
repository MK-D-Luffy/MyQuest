import torch
from torch import nn
from typing import Optional
from dataclasses import dataclass

from transformers.models.mamba2.modeling_mamba2 import (
    Mamba2Model,
    Mamba2Config,
    Mamba2Block,
    Mamba2Cache,
    Mamba2RMSNorm
)

def create_mamba2_config(hidden_size: int, num_layers: int) -> Mamba2Config:
    """创建默认的Mamba2配置"""
    return Mamba2Config(
        head_dim=96,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        intermediate_size=hidden_size * 2,  # 默认expansion ratio为2
        num_heads=hidden_size // 32,  # 每32维一个head
        state_size=128,  # 默认state size
        conv_kernel=4,  # 默认卷积核大小
        expand=2,  # 默认expansion ratio
        layer_norm_epsilon=1e-5,
        use_bias=True,
        time_step_rank="auto",
        time_step_scale=1.0,
        time_step_min=0.001,
        time_step_max=0.1,
        time_step_init_scheme="random",
        time_step_floor=1e-4,
    )

class Mamba2Base(nn.Module):
    """基类，包含Mamba2Encoder和Mamba2Decoder的公共逻辑"""
    
    def __init__(self, config: Mamba2Config, num_layers: int, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([Mamba2Block(config, layer_idx=i) for i in range(num_layers)])
        self.num_layers = num_layers
        self.norm = norm if norm is not None else Mamba2RMSNorm(config.hidden_size, eps=config.layer_norm_epsilon)

    def _initialize_cache(self, input_tensor: torch.Tensor, use_cache: bool) -> Optional[Mamba2Cache]:
        """初始化缓存"""
        if use_cache:
            cache_params = Mamba2Cache(
                self.layers[0].config,
                input_tensor.size(0),
                dtype=input_tensor.dtype,
                device=input_tensor.device
            )
            return cache_params
        return None

    def _forward_layers(self, input_tensor: torch.Tensor, cache_params: Optional[Mamba2Cache], mask: Optional[torch.Tensor]) -> torch.Tensor:
        """通过所有层进行计算"""
        for layer in self.layers:
            input_tensor = layer(input_tensor, cache_params=cache_params, attention_mask=mask)
        return input_tensor

class Mamba2Encoder(Mamba2Base):
    """Mamba2Encoder类似于TransformerEncoder的结构,但使用Mamba2Block作为核心组件"""
    
    @staticmethod
    def build(hidden_size: int, num_layers: int) -> "Mamba2Encoder":
        """便捷的构建方法"""
        config = create_mamba2_config(hidden_size, num_layers)
        model = Mamba2Encoder(config, num_layers)
        model.apply(Mamba2Encoder._initialize_weights)  # 调用初始化方法
        return model

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
        use_cache: bool = True,
    ) -> torch.Tensor:
        cache_params = self._initialize_cache(src, use_cache)
        output = self._forward_layers(src, cache_params, src_key_padding_mask)
        return self.norm(output)

    @staticmethod
    def _initialize_weights(module):
        """为缺失参数的层进行初始化"""
        if isinstance(module, nn.LayerNorm):
            nn.init.constant_(module.bias, 0.0)
            nn.init.ones_(module.weight)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

class Mamba2Decoder(Mamba2Base):
    """Mamba2Decoder类似于TransformerDecoder的结构,但使用Mamba2Block作为核心组件"""
    
    @staticmethod
    def build(hidden_size: int, num_layers: int) -> "Mamba2Decoder":
        """便捷的构建方法"""
        config = create_mamba2_config(hidden_size, num_layers)
        return Mamba2Decoder(config, num_layers)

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
        cache_params = self._initialize_cache(tgt, use_cache)

        # 将memory拼接到输入中,让mamba可以同时处理tgt和memory
        combined_input = torch.cat([memory, tgt], dim=1)

        # 通过所有层进行计算
        output = self._forward_layers(combined_input, cache_params, None)

        # 只取tgt部分的输出
        output = output[:, memory.size(1):]

        return self.norm(output)
