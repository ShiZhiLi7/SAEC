import torch
import torch.nn as nn
import numpy as np
import os
from sklearn.decomposition import DictionaryLearning
from model.clip import clip
from model.utils import load_clip_model, TextEncoder

# ==============================================================================
# 1. Unknown Prompt Generator (重写版：基于固定模版的语义填空)
#    核心思想：固定 "a photo of a [X]"，只学习 [X]，其中 [X] 由 PCA 基底线性组合而成。
# ==============================================================================
class UnknownPromptGenerator(nn.Module):
    def __init__(self, clip_model, target_class_names, num_open_prompts, n_ctx, o_ctx, n_components, device):
        super().__init__()
        self.device = device
        self.o_cls = num_open_prompts  # 未知类数量 (e.g., 50)
        self.n_ctx = n_ctx
        self.n_utx = o_ctx
        ctx_dim = clip_model.ln_final.weight.shape[0]

        
        # --- A. PCA 基底提取 (保持你之前的 Masking Padding 逻辑) ---
        vec_path = f'dictionary_basis_{n_components}_fix.txt'
        centers = None
        if os.path.exists(vec_path):
            print(f"[UnknownPromptGen] Loading PCA vectors from {vec_path}")
            try:
                centers = np.loadtxt(vec_path)
                # 检查加载的维度是否匹配
                if centers.shape[0] != n_components:
                    print(f"[Warning] Loaded PCA dim {centers.shape[0]} != expected {n_components}. Recomputing...")
                    centers = None # 触发重新计算
            except Exception as e:
                print(f"[Error] Failed to load PCA file: {e}. Recomputing...")
                centers = None
        if centers is None:
            centers = self.compute_dictionary_basis(clip_model, target_class_names, n_components, device, vec_path)

        self.register_buffer("open_vectors", torch.from_numpy(centers).float())
        self.open_w = nn.Parameter(torch.empty(self.o_cls, n_components))

        print(f'[UnknownPromptGen] Init Linear Weights W: {self.open_w.shape} (Should be [{self.o_cls}, {n_components}])')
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
            print(f"Initializing context with random vectors ({self.n_ctx})")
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


    def compute_dictionary_basis(self, clip_model, class_names, n_components, device, save_path):
        print(f"[DictionaryLearning] Computing vectors from {len(class_names)} classes...")
        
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
        print(f"Fitting on {points.shape[0]} valid tokens.")
        
        # 确保组件数不超过样本数
        actual_components = min(n_components, points.shape[0])

        
        dict_learner = DictionaryLearning(
        n_components=n_components, 
        alpha=1.0, 
        max_iter=1000,
        fit_algorithm='lars'
    )
        dict_learner.fit(points)
        # components_ 即为我们要的基向量 (n_components, Dim)
        centers = dict_learner.components_
        # 归一化基向量，这对 CLIP 空间很重要
        centers = centers / np.linalg.norm(centers, axis=1,keepdims=True)

        return centers
    
    def forward(self):
        # ===============================================================
        # 1. 权重准备与噪声注入 (策略 C)
        # ===============================================================
        # 取出原始权重
        noise_scale = 0.1
        weight = self.open_w
        
        # 【核心修改】只在训练模式下加入随机噪声
        # self.training 是 nn.Module 自带的属性，调用 model.train() 时为 True，model.eval() 时为 False
        if self.training:
            # 生成与权重形状相同的高斯噪声 N(0, scale)
            noise = torch.randn_like(weight) * noise_scale
            # 将噪声叠加到权重上 (这是临时的，不会改变 self.open_w 的值)
            weight = weight + noise
            
        # ===============================================================
        # 2. 生成 Unknown Word Embedding
        # ===============================================================
        # 使用 (可能是加噪后的) 权重与基向量相乘
        # weight: [o_cls, n_pca] @ open_vectors: [n_pca, Dim] -> [o_cls, Dim]
        unknown_vector = torch.mm(weight, self.open_vectors)
        
        # ===============================================================
        # 3. 维度扩展 (修复模型一的 Bug)
        # ===============================================================
        # 模型一错误地只使用 unsqueeze(1)，导致长度为 1。
        # 这里我们需要将其扩展为 n_utx (比如 30) 的长度，模拟一个完整的句子/短语。
        # [o_cls, Dim] -> [o_cls, 1, Dim] -> [o_cls, n_utx, Dim]
        names = unknown_vector.unsqueeze(1).expand(-1, self.n_utx, -1)

        # ===============================================================
        # 4. 准备 Context (修复模型一的 Bug)
        # ===============================================================
        # 模型一忽略了 self.ctx。我们需要将其加入。
        # [n_ctx, Dim] -> [o_cls, n_ctx, Dim]
        if self.ctx.dim() == 2:
            ctx = self.ctx.unsqueeze(0).expand(self.o_cls, -1, -1)
        else:
            ctx = self.ctx # 防御性编程

        # ===============================================================
        # 5. 准备 Prefix / Suffix
        # ===============================================================
        prefix = self.token_prefix.expand(self.o_cls, -1, -1)
        suffix = self.token_suffix.expand(self.o_cls, -1, -1)

        # ===============================================================
        # 6. 最终拼接
        # ===============================================================
        # 结构: [SOS] + [Context] + [Unknown_Text(加噪)] + [EOS]
        prompts = torch.cat(
            [prefix, ctx, names, suffix],
            dim=1
        )
        
        return prompts, self.tokenized_prompts


# ==============================================================================
# 2. Known Prompt Generator (保持你修正后的版本)
# ==============================================================================
class KnownPromptGenerator(nn.Module):
    def __init__(self, clip_model, classnames, n_ctx, device):
        super().__init__()
        self.device = device
        self.n_cls = len(classnames)
        ctx_dim = clip_model.ln_final.weight.shape[0]

        # 初始化 Context
        ctx_init = None
        if ctx_init:
            print(f'[KnownPromptGen] Init context with: "{ctx_init}"')
            ctx_init = ctx_init.replace("_", " ")
            n_ctx_len = len(ctx_init.split(" ")) 
            
            # 【关键】更新 self.n_ctx
            self.n_ctx = n_ctx_len 
            
            prompt = clip.tokenize(ctx_init).to(device)
            with torch.no_grad():
                embedding = clip_model.token_embedding(prompt)
            
            ctx_vectors = embedding[0, 1: 1 + n_ctx_len, :]
            prompt_prefix = ctx_init
        else:
            self.n_ctx = n_ctx
            ctx_vectors = torch.empty(self.n_ctx, ctx_dim)
            nn.init.normal_(ctx_vectors, std=0.02)
            prompt_prefix = " ".join(["X"] * self.n_ctx)

        self.context = nn.Parameter(ctx_vectors)

        classnames = [name.replace("_", " ") for name in classnames]
        raw_prompts = [prompt_prefix + " " + name + "." for name in classnames]

        tokenized_prompts = torch.cat([clip.tokenize(p) for p in raw_prompts]).to(device)
        self.register_buffer("tokenized_prompts", tokenized_prompts)

        with torch.no_grad():
            embedding = clip_model.token_embedding(tokenized_prompts)

        self.register_buffer("token_prefix", embedding[:, :1, :])  # SOS
        self.register_buffer("token_suffix", embedding[:, 1 + self.n_ctx:, :])  # CLS, EOS

    def forward(self):
        ctx = self.context
        if ctx.dim() == 2:
            ctx = ctx.unsqueeze(0).expand(self.n_cls, -1, -1)

        prefix = self.token_prefix
        suffix = self.token_suffix

        prompts = torch.cat(
            [prefix, ctx, suffix],
            dim=1
        )

        return prompts, self.tokenized_prompts


# ==============================================================================
# 3. Dual Prompt Manager & CustomCLIP (保持原样，逻辑没变)
# ==============================================================================
class DualPromptManager(nn.Module):
    def __init__(self, clip_model, known_class_names, target_class_names, n_ctx, o_ctx, n_components, num_open_prompts, device):
        super().__init__()
        self.known_generator = KnownPromptGenerator(
            clip_model, known_class_names, n_ctx, device
        )
        self.unknown_generator = UnknownPromptGenerator(
            clip_model, target_class_names, num_open_prompts, n_ctx, o_ctx, n_components, device
        )

    def forward(self):
        p_known, t_known = self.known_generator()
        p_unknown, t_unknown = self.unknown_generator()
        return p_unknown, t_unknown, p_known, t_known


class CustomCLIP(nn.Module):
    def __init__(
            self,
            clip_model_path: str,
            known_class_names: list,
            target_class_names: list,
            n_ctx: int = 16,
            o_ctx: int = 30,
            n_components: int = 100,
            num_open_prompts: int = 50,
            device: torch.device = torch.device("cuda")
    ):
        super().__init__()
        self.device = device
        
        clip_model = load_clip_model(clip_model_path).to(device)
        self.clip_model = clip_model
        
        # 冻结 Logit Scale (推荐操作，防止 Margin Loss 失效)
        # self.logit_scale = clip_model.logit_scale
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_scale.requires_grad = False 
        
        clip_model.float()

        self.image_encoder = clip_model.visual
        self.text_encoder = TextEncoder(clip_model)

        self.prompt_learner = DualPromptManager(
            clip_model, known_class_names, target_class_names, 
            n_ctx, o_ctx, n_components, num_open_prompts, self.device
        )

    def forward(self, image):
        image_features = self.image_encoder(image)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        p_open, t_open, p_close, t_close = self.prompt_learner()
        logit_scale = self.logit_scale.exp()

        open_text_features = self.text_encoder(p_open, t_open)
        open_text_features = open_text_features / open_text_features.norm(dim=-1, keepdim=True)
        
        close_text_features = self.text_encoder(p_close, t_close)
        close_text_features = close_text_features / close_text_features.norm(dim=-1, keepdim=True)

        open_logits = logit_scale * image_features @ open_text_features.t()
        close_logits = logit_scale * image_features @ close_text_features.t()

        logits_all = torch.cat([close_logits, open_logits], dim=1)

        np.save('open_text_features.npy',open_text_features.cpu().numpy())
        np.save('close_text_features.npy', close_text_features.cpu().numpy())
        # 返回特征用于正则化
        return logits_all, close_logits, open_text_features, close_text_features,image_features