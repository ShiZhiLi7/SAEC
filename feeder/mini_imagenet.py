import os
import random
import os.path as osp
import torch
import random
import pandas as pd
from torch.utils.data import Dataset, DataLoader, Subset,TensorDataset
from PIL import Image
from feeder.utils import sample_shot_per_class, get_transforms
import copy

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


class MiNiImageNetDataset(Dataset):
    def __init__(self, root, split='train', transform=None):
        self.root = os.path.join(root)
        self.split = split
        self.transform = transform
        self.data_path = os.path.join(self.root, 'images')

        self.samples = []
        if split == 'train':
            self._load_train()
        elif split == 'val':
            self._load_val()
        else:
            raise ValueError("split must be 'train' or 'val'")

    def _load_train(self):
        train_file_path = osp.join(self.root, 'train.csv')
        train_df = pd.read_csv(train_file_path)
        train_label_series = train_df['label']
        train_category_names = train_label_series.unique().tolist()
        self.wnid_to_idx = {wnid: i for i, wnid in enumerate(train_category_names)}

        for _, row in train_df.iterrows():
            filename = osp.join(self.data_path,row['filename'])
            wnid = row['label']
            label = self.wnid_to_idx[wnid]  # 根据label获取对应的索引
            self.samples.append((filename,label, wnid))


    def _load_val(self):
        test_file_path = osp.join(self.root, 'test.csv')
        test_df = pd.read_csv(test_file_path)
        test_label_series = test_df['label']

        val_file_path = osp.join(self.root, 'val.csv')
        val_df = pd.read_csv(val_file_path)
        val_label_series = val_df['label']

        test_category_names = test_label_series.unique().tolist()
        val_category_names = val_label_series.unique().tolist()
        n_test_category_names = test_category_names + val_category_names

        self.wnid_to_idx = {wnid: i+64 for i, wnid in enumerate(n_test_category_names)}

        for _, row in test_df.iterrows():
            filename = osp.join(self.data_path,row['filename'])
            wnid = row['label']
            label = self.wnid_to_idx[wnid]  # 根据label获取对应的索引
            self.samples.append((filename,label, wnid))
        for _, row in val_df.iterrows():
            filename = osp.join(self.data_path,row['filename'])
            wnid = row['label']
            label = self.wnid_to_idx[wnid]  # 根据label获取对应的索引
            self.samples.append((filename,label, wnid))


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
class Mini_ImageNet_OSR:
    def __init__(self, known, unknown, dataroot='./data/mini_imagenet', debug=True, use_gpu=True,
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
        full_trainset_aug = MiNiImageNetDataset(
            os.path.join(dataroot, 'mini_imagenet_100'),
            split='train',
            transform=train_transform
        )
        # 测试集加载器 (无增强) -> 用于构建测试集
    

        trainset_raw = self._filter_dataset(full_trainset_aug)
        id_testset_raw = copy.deepcopy(trainset_raw)

        # ----------------------------------------------------------
        # 2. 核心逻辑：划分 80% Pool 和 20% Test，再从 Pool 抽 16-shot
        # ----------------------------------------------------------
        if debug:
            # Debug 模式：简单取少量数据，避免等待
            total_len = len(trainset_raw)
            all_indices = list(range(total_len))
            train_indices = all_indices[:50]  # 假装取了 shot 个
            test_indices = all_indices[50: 100]
        else:
            split_ratio = 0.8
            print(
                f'Mini_ImageNet_OSR: Splitting dataset {split_ratio * 100:.0f}% Pool / {(1 - split_ratio) * 100:.0f}% Test...')

            # 第一步：划分 80% (Pool) 和 20% (Test)
            pool_indices, test_indices = self._split_train_test_indices(
                trainset_raw,
                split_ratio=split_ratio
            )

            print(f'Mini_ImageNet_OSR: Sampling 16-shot from the {(split_ratio) * 100:.0f}% Pool...')

            # 第二步：仅从 pool_indices (80%) 中抽取 16-shot
            # 注意：sample_shot_per_class 默认是对整个 dataset 抽样
            # 我们需要先构建一个 Subset 作为 Pool，再抽样
            # 这里的技巧是：先创建一个临时的 Subset
            pool_subset = Subset(trainset_raw, pool_indices)

            # 对这个 subset 进行 16-shot 采样
            # sample_shot_per_class 返回的是 subset 内部的相对索引
            if shot:
                print(f'Tiny_ImageNet_OSR  trainset   shot  is  16  !!!')
                subset_train_indices = sample_shot_per_class(pool_subset, shot=16)

                # 将相对索引映射回原始 dataset 的绝对索引
                train_indices = [pool_indices[i] for i in subset_train_indices]
            else:
                train_indices = pool_indices
        # 训练集：使用 final_train_indices，配合带增强的 transform
        train_dataset = Subset(trainset_raw, train_indices)
        # 测试集：使用 test_indices (那20%的数据)，配合无增强的 transform
        test_dataset = Subset(id_testset_raw, test_indices)

        self.train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory
        )



        # 步骤2：用空数据集初始化DataLoader
        self.test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        # ----------------------------------------------------------
        # 2. 构建测试集 (Source: Val Split, Filter: Known)
        # ----------------------------------------------------------
        full_outset = MiNiImageNetDataset(
            os.path.join(dataroot, 'mini_imagenet_100'),
            split='val',
            transform=transform
        )


        outset = self._filter_dataset(full_outset)
        if debug:
            outset = Subset(outset, range(min(50, len(outset))))
        self.out_loader = DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory
        )
        print(f"Tiny-ImageNet OSR Ready: Train {len(train_dataset)}, Test{len(test_dataset)}, Out {len(outset)}")

    def _filter_dataset(self, dataset):

        filtered_samples = []
        for path, target,wind in dataset.samples:
            filtered_samples.append((path, target))

        return FilteredDataset(filtered_samples, dataset.transform)

    def _split_train_test_indices(self, dataset, split_ratio=0.8):
        """
        按类别将数据划分为 Pool (80%) 和 Test (20%)
        """
        label_to_indices = {}
        # 1. 按类别归组索引
        for idx, (_, label) in enumerate(dataset.samples):
            if label not in label_to_indices:
                label_to_indices[label] = []
            label_to_indices[label].append(idx)

        pool_indices = []
        test_indices = []

        # 2. 对每个类别进行打乱和切分
        for label, indices in label_to_indices.items():
            # 确保随机性，使得每次运行划分不同（如果需要固定划分，可在此设置 seed）
            # random.seed(42)
            random.shuffle(indices)

            split_point = int(len(indices) * split_ratio)

            # 前 80% 放入 Pool
            pool_indices.extend(indices[:split_point])
            # 后 20% 放入 Test
            test_indices.extend(indices[split_point:])

        return pool_indices, test_indices
