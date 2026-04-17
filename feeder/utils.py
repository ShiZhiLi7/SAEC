
import torch
import numpy as np
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import Subset

def sample_shot_per_class_new(dataset, shot=16, seed=42):
    """
    从数据集中为每个类别采样指定shot数的样本（16-shot）
    优化版：直接访问 targets，避免读取图像数据
    """
    # 固定随机种子
    np.random.seed(seed)
    
    # 1. 高效获取所有标签
    # 检查是否是被 Subset 包裹的数据集 (如 debug 模式或拆分后)
    if isinstance(dataset, Subset):
        # 获取原始数据集的 targets
        if hasattr(dataset.dataset, 'targets'):
            # CIFAR系列通常有 targets
            full_targets = np.array(dataset.dataset.targets)
        elif hasattr(dataset.dataset, 'labels'):
            # 部分自定义数据集使用 labels
            full_targets = np.array(dataset.dataset.labels)
        else:
            raise AttributeError("Dataset need 'targets' or 'labels' attribute")
            
        # 只取出当前 Subset 包含的那些索引对应的标签
        # 注意：dataset.indices 是 Subset 中保留的原始索引
        current_targets = full_targets[dataset.indices]
        # 建立 0~len(subset)-1 到 原始索引 的映射
        # 我们需要返回的是针对该 dataset (Subset) 的索引，即 0, 1, 2...
        # 但如果我们返回的是 subset 内部的相对索引，之后再次 subset 会很麻烦
        # 通常 sample_shot 返回的是可以直接用于构建新 Subset 的索引
        
        # 为了简单起见，我们这里处理逻辑是：
        # 我们需要返回的是“相对于传入 dataset 的索引列表”
        target_source = current_targets
    else:
        # 普通数据集
        if hasattr(dataset, 'targets'):
            target_source = np.array(dataset.targets)
        else:
            raise AttributeError("Dataset need 'targets' attribute")

    # 2. 向量化查找索引 (比 for 循环快很多)
    unique_classes = np.unique(target_source)
    sampled_indices = []

    for label in unique_classes:
        # np.where 返回的是原数组中的下标，即我们需要的 idx
        indices = np.where(target_source == label)[0]
        
        if len(indices) >= shot:
            sampled_idx = np.random.choice(indices, size=shot, replace=False)
        else:
            sampled_idx = indices
            print(f"警告：类别 {label} 仅包含 {len(indices)} 个样本，不足 {shot}-shot，已取全部")
        
        sampled_indices.extend(sampled_idx)

    # 3. 打乱
    np.random.shuffle(sampled_indices)
    
    return sampled_indices

def sample_shot_per_class(dataset, shot=16, seed=42):
    """
    从数据集中为每个类别采样指定shot数的样本（16-shot）
    :param dataset: 已过滤后的CIFAR100_Filter数据集（仅包含known/unknown类别）
    :param shot: 每类采样样本数（默认16-shot）
    :param seed: 随机种子，保证采样可复现
    :return: 采样后的样本索引列表
    """
    # 固定随机种子，确保每次采样结果一致
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 步骤1：按类别分组样本索引
    class_to_indices = {}
    for idx in range(len(dataset)):
        # CIFAR100的标签是第二个返回值（dataset[idx] = (img, label)）
        _, label = dataset[idx]
        if label not in class_to_indices:
            class_to_indices[label] = []
        class_to_indices[label].append(idx)

    # 步骤2：为每个类别采样shot个样本
    sampled_indices = []
    for label, indices in class_to_indices.items():
        # 若该类样本数≥shot，随机采样shot个；否则取全部
        if len(indices) >= shot:
            sampled_idx = np.random.choice(indices, size=shot, replace=False).tolist()
        else:
            sampled_idx = indices  # 不足shot时取全部
            print(f"警告：类别{label}仅包含{len(indices)}个样本，不足{shot}-shot，已取全部")
        sampled_indices.extend(sampled_idx)

    # 步骤3：打乱采样后的索引（可选，保证类别混合）
    np.random.shuffle(sampled_indices)
    return sampled_indices

def get_transforms(img_size):
    # CLIP 官方的归一化参数
    normalize = transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                     std=(0.26862954, 0.26130258, 0.27577711))

    # 【修改 2】 训练/测试变换必须包含 Resize(224) 和 Normalize
    # 注意：CIFAR原图很小(32)，直接拉伸到224通常使用 Bicubic 插值效果更好
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        normalize
    ])

    # 如果你要做 Few-shot 训练，Train Transform 可以加一些增强，但也必须保持 224 和 Norm
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize
    ])
    return transform, train_transform
