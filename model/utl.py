import os

import torch
import torch.nn as nn

import numpy as np
from sklearn.decomposition import PCA
from model.clip import clip
from model.clip.simple_tokenizer import SimpleTokenizer as _Tokenizer
from model.utils import load_clip_model,TextEncoder
# -------------------------- 辅助函数 --------------------------

_tokenizer = _Tokenizer()

class UnknownPromptGenerator(nn.Module):
    def __init__(self, clip_model, target_class_names, num_open_prompts, n_ctx, o_ctx, n_pca_components, device):
        super().__init__()
        self.device = device
        
        self.n_ctx = n_ctx
        self.n_utx = o_ctx
        self.o_cls = num_open_prompts
        self.n_pca = n_pca_components  # 保存 PCA 维度供后续使用
        ctx_dim = clip_model.ln_final.weight.shape[0]
        
        # ================== 1. U^2WO: 通用未知词基构建 (PCA) ==================
        vec_path = f'pca_{n_pca_components}_fix.txt'
        centers = None
        if os.path.exists(vec_path):
            print(f"[UnknownPromptGen] Loading PCA vectors from {vec_path}")
            try:
                centers = np.loadtxt(vec_path)
                # 检查加载的维度是否匹配
                if centers.shape[0] != n_pca_components:
                    print(f"[Warning] Loaded PCA dim {centers.shape[0]} != expected {n_pca_components}. Recomputing...")
                    centers = None # 触发重新计算
            except Exception as e:
                print(f"[Error] Failed to load PCA file: {e}. Recomputing...")
                centers = None

        if centers is None:
            # 如果文件不存在或加载失败，重新计算
            # 这里的 compute_pca 需要是 self 的方法，或者定义在外部
            centers = self.compute_pca(clip_model, target_class_names, n_pca_components, device, vec_path)

        # 注册 Buffer: (F, Dim)
        self.register_buffer("open_vectors", torch.from_numpy(centers).float())
        
        # 【关键修正】权重矩阵形状应为 (N, F) -> (num_open_prompts, n_pca_components)
        self.open_w = nn.Parameter(torch.empty(self.o_cls, self.n_pca))

        print(f'[UnknownPromptGen] Init Linear Weights W: {self.open_w.shape} (Should be [{self.o_cls}, {self.n_pca}])')
        nn.init.normal_(self.open_w, std=0.02)
      
        # ================== 2. Context 初始化逻辑 ==================
        print("[UnknownPromptGen] Initializing generic context")
        # UTL 论文中未知类通常使用随机初始化 Context
        ctx_init = None 
        if ctx_init:
            print(f"Initializing context with: '{ctx_init}'")
            ctx_init = ctx_init.replace("_", " ")
            n_ctx_len = len(ctx_init.split(" "))
            # 注意：如果使用了手动初始化，是否需要强制修改 self.n_ctx? 
            # 通常为了保持对齐，建议保持 self.n_ctx 不变，或者确保 ctx_init 长度就是 n_ctx
            prompt = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt)
            ctx_vectors = embedding[0, 1: 1 + n_ctx_len, :]
        else:
            print(f"Initializing context with random vectors (len={n_ctx})")
            ctx_vectors = torch.empty(n_ctx, ctx_dim)
            nn.init.normal_(ctx_vectors, std=0.02)

        self.ctx = nn.Parameter(ctx_vectors)

        # ================== 3. 构造模板提取 Prefix/Suffix ==================
        # 结构: [SOS] [Context(P)] [UnknownText(M)] [EOS]
        dummy_prompt = " ".join(["X"] * (self.n_ctx + self.n_utx)) + "."
        tokenized_dummy = clip.tokenize(dummy_prompt).to(device)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_dummy)

        # 提取固定部分
        self.register_buffer("token_prefix", embedding[:, :1, :]) # SOS
        # Suffix 从 1 + P + M 开始
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx + self.n_utx:, :])

        # 保存 Tokenized Prompts
        self.register_buffer("tokenized_prompts", tokenized_dummy.repeat(self.o_cls, 1))

    def compute_pca(self, clip_model, class_names, n_components, device, save_path):
        """辅助函数：计算 PCA 基向量"""
        print(f"[PCA] Computing vectors from {len(class_names)} classes...")
        
        all_valid_embeddings = []
        batch_size = 500
        for i in range(0, len(class_names), batch_size):
            batch_names = class_names[i:i+batch_size]
            tokenized = torch.cat([clip.tokenize(p) for p in batch_names]).to(device)
            
            with torch.no_grad():
                embedding = clip_model.token_embedding(tokenized).type(torch.float32)
            
            for j in range(len(batch_names)):
                eos_idx = tokenized[j].argmax()
                # 提取 SOS 到 EOS 之间的词向量
                valid_vecs = embedding[j, 1:eos_idx, :]
                all_valid_embeddings.append(valid_vecs.cpu().numpy())
        
        points = np.concatenate(all_valid_embeddings, axis=0)
        print(f"[PCA] Fitting on {points.shape[0]} valid tokens.")
        
        # 确保组件数不超过样本数
        actual_components = min(n_components, points.shape[0])
        pca = PCA(n_components=actual_components)
        pca.fit(points)
        
        centers = pca.components_ # (F, Dim)
        
        # 如果样本不够，补零 (极端情况)
        if actual_components < n_components:
            print(f"[PCA Warning] Padding components from {actual_components} to {n_components}")
            padding = np.zeros((n_components - actual_components, centers.shape[1]))
            centers = np.concatenate([centers, padding], axis=0)
            
        np.savetxt(save_path, centers)
        return centers

    def forward(self):
        # 1. 生成未知文本特征 (U_k)
        # formula: U = W @ Q
        # W: (N, F), Q: (F, Dim) -> unknown_vector: (N, Dim)
        unknown_vector = torch.mm(self.open_w, self.open_vectors)
        
        # 2. 扩展维度以匹配序列长度 M
        # (N, Dim) -> (N, M, Dim)
        names = unknown_vector.unsqueeze(1).expand(-1, self.n_utx, -1)
        
        # 3. 准备 Context
        # (n_ctx, Dim) -> (N, n_ctx, Dim)
        ctx = self.ctx.unsqueeze(0).expand(self.o_cls, -1, -1)
        
        # 4. 准备 Prefix/Suffix
        prefix = self.token_prefix.expand(self.o_cls, -1, -1)
        suffix = self.token_suffix.expand(self.o_cls, -1, -1)

        # 5. 拼接
        prompts = torch.cat(
            [prefix, ctx, names, suffix],
            dim=1,
        )
        
        return prompts, self.tokenized_prompts

class KnownPromptGenerator(nn.Module):
    """
    【UTL 核心逻辑重构版】
    职责：
    1. 维护已知类的 Context。
    2. 生成已知类的 Prompt Embedding。
    """

    def __init__(self, clip_model, classnames,n_ctx, device):
        super().__init__()
        self.device = device

        self.n_cls = len(classnames)
        self.n_ctx = n_ctx
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # 初始化 Context
        print("[KnownGen] Initializing context with: 'a photo of a'")
        ctx_init = "a photo of a"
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

        # "a photo of a" 初始化了它。此时，它的数值严格对应这 4 个英文单词的 Embedding。随着训练进行，self.context 里的数值会发生微小的变化。
        self.context = nn.Parameter(ctx_vectors)

        # 构造 Prompts 以提取 Prefix/Suffix
        classnames = [name.replace("_", " ") for name in classnames]
        # 这里的 prompt 只是为了拿到 token id，真正的 embedding 会在 forward 拼
        raw_prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in raw_prompts]).to(device)
        self.register_buffer("tokenized_prompts", tokenized_prompts)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts)

        # 提取固定部分
        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])  # CLS, EOS

    def forward(self):
        ctx = self.context
        # 如果是 CSC (Class Specific Context)，ctx 已经是 (N_cls, n_ctx, D)
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        prompts = torch.cat(
            [prefix, ctx, suffix],
            dim=1
        )

        return prompts, self.tokenized_prompts


class DualPromptManager(nn.Module):
    """
    统一管理 Known 和 Unknown 的生成器
    """
    def __init__(self, clip_model, known_class_names,target_class_names,n_ctx,o_ctx,pca_n_components,num_open_prompts, device):
        super().__init__()

        self.known_generator = KnownPromptGenerator(
            clip_model, known_class_names,n_ctx, device
        )

        self.unknown_generator = UnknownPromptGenerator(
            clip_model, target_class_names,num_open_prompts,n_ctx,o_ctx,pca_n_components, device
        )

    def forward(self):
        # 分别生成
        p_known, t_known = self.known_generator()
        p_unknown, t_unknown = self.unknown_generator()

        return p_unknown, t_unknown, p_known, t_known


class CustomCLIP(nn.Module):
    """
    UTL 版本的 CustomCLIP
    """

    def __init__(
                self,
                clip_model_path: str,
                known_class_names: list,
                target_class_names: list,
                n_ctx: int = 16,
                o_ctx: int = 30,
                pca_n_components: int = 100,
                num_open_prompts: int = 20,  # 【新增参数】N 的数量，例如 5
                device: torch.device = torch.device("cuda")
        ):
        super().__init__()

        self.device = device
        
        clip_model = load_clip_model(clip_model_path).to(device)
        self.clip_model = clip_model
        # self.logit_scale = clip_model.logit_scale
        temperature = 0.1
        self.fixed_logit_scale = 1.0 / temperature

        
        clip_model.float()

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)

        # 统一的 Prompt 管理器 (替代原本的 D_PromptLearner)
        self.prompt_learner = DualPromptManager(clip_model,known_class_names,
             target_class_names, n_ctx,o_ctx,pca_n_components,num_open_prompts,self.device
        )


    def forward(self, image):
        # 1. Image Encoding
        image_features = self.image_encoder(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # 2. Prompt Generation
        # p_*: (N_cls, L, D), t_*: (N_cls, L)
        p_open, t_open, p_close, t_close = self.prompt_learner()

        # 3. Text Encoding & Logits Calculation
        logit_scale = self.fixed_logit_scale

        # --- Open (Unknown) Logits ---
        open_text_features = self.text_encoder(p_open, t_open)
        open_text_features = open_text_features / open_text_features.norm(dim=-1, keepdim=True)
        open_logits = logit_scale * image_features @ open_text_features.t()

        # --- Close (Known) Logits ---
        close_text_features = self.text_encoder(p_close, t_close)
        close_text_features = close_text_features / close_text_features.norm(dim=-1, keepdim=True)
        close_logits = logit_scale * image_features @ close_text_features.t()

        logits_all = torch.cat([close_logits, open_logits], dim=1)

        return logits_all, close_logits, open_text_features, close_text_features