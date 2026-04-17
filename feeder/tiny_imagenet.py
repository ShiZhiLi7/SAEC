import os
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
from feeder.utils import sample_shot_per_class, get_transforms


# =========================================================
# 1. 基础 Dataset 类 (保持不变)
# =========================================================
class FilteredDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label


class TinyImageNetDataset(Dataset):
    def __init__(self, root, split='train', transform=None):
        self.root = os.path.join(root)
        self.split = split
        self.transform = transform

        # 读取 wnids.txt 获取所有 200 个类别的顺序
        wnids_path = os.path.join(root, 'wnids.txt')

        with open(wnids_path, 'r') as f:
            self.wnids = [line.strip() for line in f.readlines()]
        # 构建 ID 映射: 'n01443537' -> 0
        self.wnid_to_idx = {wnid: i for i, wnid in enumerate(self.wnids)}

        self.samples = []
        if split == 'train':
            self._load_train()
        elif split == 'val':
            self._load_val()
        else:
            raise ValueError("split must be 'train' or 'val'")

    def _load_train(self):
        train_dir = os.path.join(self.root, 'train')
        for wnid in self.wnids:
            img_dir = os.path.join(train_dir, wnid, 'images')
            if not os.path.exists(img_dir):
                continue

            # 使用 wnid 查找到对应的 int ID
            class_idx = self.wnid_to_idx[wnid]

            for img_name in os.listdir(img_dir):
                if img_name.endswith('.JPEG'):
                    path = os.path.join(img_dir, img_name)
                    self.samples.append((path, class_idx,wnid))

    def _load_val(self):
        val_dir = os.path.join(self.root, 'val')
        ann_file = os.path.join(val_dir, 'val_annotations.txt')
        with open(ann_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    continue
                img_name, wnid = parts[0], parts[1]
                if wnid in self.wnid_to_idx:
                    path = os.path.join(val_dir, 'images', img_name)
                    class_idx = self.wnid_to_idx[wnid]
                    self.samples.append((path, class_idx,wnid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target,wind = self.samples[idx]
        image = Image.open(path).convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        return image, target


# =========================================================
# 2. OSR 封装类 (已修正)
# =========================================================
class Tiny_ImageNet_OSR:
    def __init__(self, known, unknown, dataroot='./data/tiny_imagenet', debug=True, use_gpu=True,
                 num_workers=0, batch_size=32, img_size=224, shot=True):
        """
        Args:
            known (list[int]): 已知类别的 ID 列表 (例如 [0, 5, 10...])
            unknown (list[int]): 未知类别的 ID 列表
            dataroot (str): 数据集根目录
        """

        # 设置 GPU 锁页内存
        pin_memory = True if use_gpu else False

        # 获取转换函数
        transform, train_transform = get_transforms(img_size)

        # ----------------------------------------------------------
        # 1. 构建训练集 (Source: Train Split, Filter: Known)
        # ----------------------------------------------------------
        full_trainset = TinyImageNetDataset(
            os.path.join(dataroot, 'tiny-imagenet-200'),
            split='train',
            transform=train_transform
        )

        # 过滤并重映射标签 (Label: 0 ~ num_known-1)
        trainset = self._filter_dataset(full_trainset, known, remap=True)
        if debug:
            # Debug 模式只取前 50 张
            trainset = Subset(trainset, range(min(50, len(trainset))))
        else:
            # Few-shot 采样: 确保每个类取 shot 张图片
            if shot:
                print(f'Tiny_ImageNet_OSR  trainset   shot  is  16  !!!')
                train_indices = sample_shot_per_class(trainset, shot=16)
            trainset = Subset(trainset, train_indices)

        self.train_loader = DataLoader(
            trainset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        )

        # ----------------------------------------------------------
        # 2. 构建测试集 (Source: Val Split, Filter: Known)
        # ----------------------------------------------------------
        full_testset = TinyImageNetDataset(
            os.path.join(dataroot, 'tiny-imagenet-200'),
            split='val',
            transform=transform
        )
        # 过滤并重映射标签 (Label: 0 ~ num_known-1)
        # 注意：这里使用的是 Validation Set 中的 Known 类部分作为 Test Set
        testset = self._filter_dataset(full_testset, known, remap=True)
        if debug:
            testset = Subset(testset, range(min(50, len(testset))))

        self.test_loader = DataLoader(
            testset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )

        # ----------------------------------------------------------
        # 3. 构建开放集/未知集 (Source: Val Split, Filter: Unknown)
        # ----------------------------------------------------------
        # 重新实例化一个 testset 用于筛选 unknown，因为 dataset 是一次性的
        full_outset = TinyImageNetDataset(
            os.path.join(dataroot, 'tiny-imagenet-200'),
            split='val',
            transform=transform
        )
        # 过滤 Unknown 类
        # remap=True 会将 unknown 的标签映射为 0, 1, ..., M-1
        # 这对于 AUROC 计算是安全的，只要我们知道这些都在 OutLoader 里即可
        outset = self._filter_dataset(full_outset, unknown, remap=True)
        if debug:
            outset = Subset(outset, range(min(50, len(outset))))
        self.out_loader = DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )

        print(f"Tiny-ImageNet OSR Ready: Train {len(trainset)}, Test {len(testset)}, Out {len(outset)}")

    def _filter_dataset(self, dataset, allowed_classes, remap=True):
        """
        过滤数据集，只保留 allowed_classes 中的样本。

        Args:
            dataset: 原始数据集 (包含 .samples 列表)
            allowed_classes (list[int]): 允许的类别 ID 列表
            remap (bool): 是否将 Label 重映射为 0..len(allowed)-1
        """
        allowed_set = set(allowed_classes)
        filtered_samples = []

        # 预先建立索引映射以加速查找: {original_id: new_id}
        if remap:
            class_map = {original_id: new_id for new_id, original_id in enumerate(allowed_classes)}

        for path, target,wind in dataset.samples:

            if wind in allowed_set:
                if remap:
                    # 使用 Map 查找新标签
                    new_label = class_map[wind]
                    filtered_samples.append((path, new_label))
                else:
                    filtered_samples.append((path, target))

        return FilteredDataset(filtered_samples, dataset.transform)