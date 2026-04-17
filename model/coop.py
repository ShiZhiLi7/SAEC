import torch
import torch.nn as nn
from torch.nn import functional as F
from model.clip import clip
from model.clip.simple_tokenizer import SimpleTokenizer as _Tokenizer

_tokenizer = _Tokenizer()
from model.utils import load_clip_model, TextEncoder

class PromptLearner(nn.Module):
    def __init__(self, classnames, n_ctx, clip_model, device):
        super().__init__()
        n_cls = len(classnames)
        
        # 获取 CLIP 的 hidden dimension (通常是 512)
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # --- 1. Context 初始化逻辑 ---
        # ctx_init = "a_photo_of_a"  # 你可以改为 None 使用随机初始化
        ctx_init = None 
        if ctx_init:
            # 使用自然语言初始化 (例如 "a photo of a")
            print(f"Initializing context with: '{ctx_init}'")
            ctx_init = ctx_init.replace("_", " ")
            n_ctx = len(ctx_init.split(" "))
            prompt = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt)
            
            # 取出这几个词的 embedding 作为初始值
            ctx_vectors = embedding[0, 1: 1 + n_ctx, :]
            prompt_prefix = ctx_init
        else:
            # 随机初始化
            print("Initializing context with random vectors")
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * n_ctx)

        print(f'Initial context: "{prompt_prefix}"')
        print(f"Number of context words (tokens): {n_ctx}")

        # CoOp 的核心：ctx 是一个可学习的 Parameter
        self.ctx = nn.Parameter(ctx_vectors) 

        # --- 2. 准备类名 Embedding (固定部分) ---
        classnames = [name.replace("_", " ") for name in classnames]
        prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in prompts]).to(device)
        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts)

        # 注册 Buffer (不参与训练)
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + n_ctx:, :])  # CLS, EOS

        self.n_cls = n_cls
        self.n_ctx = n_ctx
        self.tokenized_prompts = tokenized_prompts 

    def forward(self):
        # CoOp 不需要输入 image_features
        ctx = self.ctx # (n_ctx, ctx_dim)
        
        # 广播 ctx 到所有类别: (n_cls, n_ctx, ctx_dim)
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        # 拼接: [SOS] + [Learnable Context] + [Class Name] + [EOS]
        prompts = torch.cat(
            [
                prefix,  # (n_cls, 1, dim)
                ctx,     # (n_cls, n_ctx, dim)
                suffix,  # (n_cls, *, dim)
            ],
            dim=1,
        )
        return prompts
        
class CustomCLIP(nn.Module):
    def __init__(
            self,
            clip_model_path: str,
            known_class_names: list,
            n_ctx: int = 16,
            device: torch.device = torch.device("cuda")
    ):
        super().__init__()
        self.device = device
        
        # 加载 CLIP
        clip_model = load_clip_model(clip_model_path).to(device)
        
        # 初始化 PromptLearner (CoOp 版本)
        self.prompt_learner = PromptLearner(known_class_names, n_ctx, clip_model, self.device)
        self.tokenized_prompts = self.prompt_learner.tokenized_prompts

        # 提取 Encoders
        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)
        self.logit_scale = clip_model.logit_scale
  

    def forward(self, image, label=None):
        # 1. 计算图像特征
        image_features = self.image_encoder(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # 2. 生成 Prompts (只生成一次，不需要针对每张图生成)
        prompts = self.prompt_learner()
        
        # 3. 计算文本特征
        tokenized_prompts = self.tokenized_prompts
        text_features = self.text_encoder(prompts, tokenized_prompts)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        # 4. 计算 Logits (矩阵乘法)
        # image_features: (Batch, Dim)
        # text_features:  (Class, Dim)
        # result: (Batch, Class)
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()

        return logits