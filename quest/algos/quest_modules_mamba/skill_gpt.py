from torch import nn
import torch
from torch.nn import functional as F
from positional_encodings.torch_encodings import PositionalEncoding1D, Summer
from quest.algos.utils.mlp_proj import MLPProj
import hydra
# import sys
# sys.path.append('/zwm/QueST/thirdparty/MaIL')
# from agents.models.oc_ddpm.mamba import MixerModel
from mamba_enc_dec import MambaEncoder, MambaDecoder
from mamba2_enc_dec import Mamba2Encoder, Mamba2Decoder

import torch
import torch.nn as nn
import torch.nn.functional as F
# from switch_transformers import SwitchTransformerBlock

import copy
import config

class SkillGPT(nn.Module):
    def __init__(self,
                 action_dim,
                 start_token,
                 vocab_size,
                 block_size,
                 n_layer,
                 n_head,
                 n_embd,
                 attn_pdrop,
                 embd_pdrop,
                 beam_size, # value of k for top k sampling
                 temperature, # temperature for sampling
                 device,
                 ):
        super().__init__()
        self.action_dim = action_dim
        self.start_token = start_token
        self.block_size = block_size
        self.n_embd = n_embd
        self.beam_size = beam_size
        self.temperature = temperature
        self.device = device
        self.tok_emb = nn.Embedding(vocab_size+1, n_embd)
        self.add_positional_emb = Summer(PositionalEncoding1D(n_embd))
        
        # self.layers = nn.ModuleList([])
        # for _ in range(2):
        #     self.layers.append(
        #         SwitchTransformerBlock(
        #             dim=n_embd,
        #             heads=n_head,
        #             dim_head=128,
        #             mult=4,
        #             dropout=0,
        #             num_experts=3
        #         )
        #     )
        highlevel_config =MambaEncoder.create_highlevel_config(
                hidden_size=n_embd,
                num_layers=3
        )
        self.highlevel = MambaEncoder.build(
            hidden_size=n_embd,
            num_layers=3,
            config=highlevel_config
        )
        self.lowlevel = MambaEncoder.build(
                hidden_size=n_embd,
                num_layers=3
        )
        
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=n_embd,
                nhead=n_head,
                dim_feedforward=4*n_embd,
                dropout=attn_pdrop,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=3,
            enable_nested_tensor=False,
        )
        
        # 初始化一个可学习的权重参数 alpha
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 初始值设为 0.5
        
        self.head = nn.Linear(n_embd, vocab_size)
        self.drop = nn.Dropout(embd_pdrop)
        self.high_lnf = nn.LayerNorm(n_embd)
        self.low_lnf = nn.LayerNorm(n_embd)
        self.lnf = nn.LayerNorm(n_embd)

    # def forward(self, idx, context):
    #     # x表示（起始技能序列，技能序列）
    #     x = self.tok_emb(idx) 
    #     x = self.add_positional_emb(x)
    #     x = torch.cat([context, x], dim=1)
    #     x = self.drop(x)

    #     # # 生成因果mask 
    #     mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
    #     x = self.decoder(x, mask=mask, is_causal=True)
    #     x = self.lnf(x)
    #     logits = self.head(x)
    #     return logits

    def forward(self, idx, context):
        # x表示（起始技能序列，技能序列）
        x = self.tok_emb(idx) 
        x = self.add_positional_emb(x)
        x = torch.cat([context, x], dim=1)
        x = self.drop(x)

        # # 生成因果mask
        mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
        x = self.decoder(x, mask=mask, is_causal=True)
        x = self.drop(x)
        residual = x
        high = self.highlevel(x)
        n_high = self.high_lnf(residual + high)
        low = self.lowlevel(x)
        n_low = self.low_lnf(residual + low)
        
        # 融合时使用动态权重
        alpha = torch.sigmoid(self.alpha)  # 确保 alpha 在 [0, 1] 范围
        x = alpha * n_high + (1 - alpha) * n_low

        x = x[:, context.size(1):, :]
        x = self.lnf(x)
        logits = self.head(x)
        return logits
    
    # def forward(self, idx, context):
    #     local_emb = context[:,1:,:]
    #     global_emb = context[:,:1,:]
    #     # x表示（起始技能序列，技能序列）
    #     x = self.tok_emb(idx) 
    #     x = self.add_positional_emb(x)
        
    #     x = torch.cat([global_emb, x], dim=1)
    #     x = self.highlevel(x)
        
    #     x = x[:,1:,:]
    #     x = torch.cat([global_emb,local_emb, x], dim=1)
        
    #     x = self.drop(x)

    #     # # 生成因果mask 
    #     mask = nn.Transformer.generate_square_subsequent_mask(x.size(1), x.device)
    #     x = self.decoder(x, mask=mask, is_causal=True)
    #     x = x[:, context.size(1):, :]
        
    #     x = self.lnf(x)
    #     logits = self.head(x)
    #     return logits
        
    # 推理
    def get_indices_top_k(self, context, codebook_size):
        # x表示起始序列，然后一步步获取下一个技能序列
        x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
        # 从start_token开始，一次性生成block_size个技能序列后再返回，也就是总共生成8个后返回。
        for i in range(self.block_size):
            if i == self.block_size-1:
                logits = self.forward(x, context)
                logits = logits[:,:,:codebook_size]
            else:
                logits = self.forward(x, context)
                logits = logits[:,:,:codebook_size]
            next_indices = top_k_sampling(logits[:,-1,:], self.beam_size, self.temperature)
            x = torch.cat([x, next_indices], dim=1)
        return x[:,1:]
    
    
def top_k_sampling(logits, k, temperature=1.0):
    # Apply temperature scaling
    scaled_logits = logits / temperature
    # Find the top k values and indices
    top_values, top_indices = torch.topk(scaled_logits, k, dim=-1)
    # Compute probabilities from top values
    top_probs = torch.softmax(top_values, dim=-1)
    # Sample token index from the filtered probabilities
    sampled_indices = torch.multinomial(top_probs, num_samples=1, replacement=True)
    # Map the sampled index back to the original logits tensor
    original_indices = top_indices.gather(-1, sampled_indices)
    return original_indices


