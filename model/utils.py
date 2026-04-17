import torch
import torch.nn as nn
import os
from model.clip import clip
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import numpy as np
class TextEncoder(nn.Module):
    def __init__(self, clip_model):
        super().__init__()
        self.transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self.text_projection = clip_model.text_projection

        self.max_seq_len = clip_model.positional_embedding.shape[0]

    def forward(self, prompts, tokenized_prompts):
        """
        Args:
            prompts: (Batch_Size, Seq_Len, Dim)
            tokenized_prompts: (Batch_Size, Seq_Len)
        """
        N, L, D = prompts.shape

        # 检测长度并填充
        if L < self.max_seq_len:
            pad_len = self.max_seq_len - L
            padding = torch.zeros(N, pad_len, D,  device=prompts.device)
            prompts = torch.cat([prompts, padding], dim=1)
        elif L > self.max_seq_len:
            prompts = prompts[:, :self.max_seq_len, :]

        x = prompts + self.positional_embedding
        x = x.permute(1, 0, 2)  # NLD -> LND
        x = self.transformer(x)
        x = x.permute(1, 0, 2)  # LND -> NLD
        x = self.ln_final(x)

        # 提取 [EOS] 特征
        cls_idx = tokenized_prompts.argmax(dim=-1)
        x = x[torch.arange(x.shape[0]), cls_idx] @ self.text_projection
        return x



def load_clip_model(model_path: str) -> torch.nn.Module:
    """加载CLIP模型到CPU，并返回构建好的模型"""
    try:
        # 尝试加载JIT格式模型
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = None
    except RuntimeError:
        # 加载state_dict格式模型
        state_dict = torch.load(model_path, map_location="cpu")
    return clip.build_model(state_dict or model.state_dict())






