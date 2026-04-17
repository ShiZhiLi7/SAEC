
import torch
import numpy as np


from torch.utils.data import Subset
from torchvision.datasets import CIFAR10
from feeder.utils import sample_shot_per_class_new,get_transforms
class CIFAR10_Filter(CIFAR10):
    """CIFAR10 Dataset with optimized filtering."""
    
    def __Filter__(self, known):
        # 将 targets 转换为 numpy 数组以便进行向量化操作
        targets_np = np.array(self.targets)
        
        # 1. 使用 np.isin 快速生成布尔掩码 (比 for 循环快得多)
        # mask 是一个布尔数组，对应位置为 True 表示该样本属于 known 类别
        mask = np.isin(targets_np, known)
        
        # 2. 筛选数据
        # self.data 已经是 numpy 数组，直接使用布尔索引
        self.data = self.data[mask]
        
        # 3. 筛选并重映射标签
        # 创建一个映射表：old_label -> new_index
        # 例如 known=[2, 5], 那么映射逻辑是 2->0, 5->1
        filtered_targets = targets_np[mask]
        
        # 使用 NumPy 数组进行快速映射
        if len(known) > 0:
            max_label = np.max(known)
            mapper = np.full(max_label + 1, -1)  # 初始化映射数组
            mapper[known] = np.arange(len(known)) # 设置已知类别的映射值
            
            # 直接通过数组索引完成所有标签的替换
            new_targets = mapper[filtered_targets]
            
            # 将结果转回 list (torchvision 标准格式)
            self.targets = new_targets.tolist()
        else:
            self.targets = []
        print(f"Filtered dataset: kept {len(self.targets)} samples.")
        

class CIFAR10_OSR(object):
    def __init__(self, known,unknown, dataroot='./data/cifar10',debug=True, use_gpu=True, num_workers=0, batch_size=32, img_size=224, shot=True):
        pin_memory = True if use_gpu else False
        self.num_classes = len(known)
        self.known = known
        self.unknown = unknown


        transform,train_transform = get_transforms(img_size)
        trainset = CIFAR10_Filter(root=dataroot, train=True, download=False, transform=train_transform)
        trainset.__Filter__(known=self.known)
        if debug:
            trainset = Subset(trainset, range(min(50, len(trainset))))
        else:
            if shot:
                print(f'CIFAR10_OSR  trainset   shot  is  16  !!!')
                train_indices = sample_shot_per_class_new(trainset, shot=16)
            trainset = Subset(trainset, train_indices)
        self.train_loader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        testset = CIFAR10_Filter(root=dataroot, train=False, download=False, transform=transform)
        testset.__Filter__(known=self.known)
        if debug:
            testset = Subset(testset, range(min(50, len(testset))))

        self.test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        outset = CIFAR10_Filter(root=dataroot, train=False, download=False, transform=transform)
        outset.__Filter__(known=self.unknown)
        if debug:
            outset = Subset(outset, range(min(50, len(outset))))
        self.out_loader = torch.utils.data.DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
