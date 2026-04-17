import torch
import numpy as np


from torch.utils.data import Subset
from torchvision.datasets import CIFAR100
from feeder.utils import sample_shot_per_class,get_transforms





class CIFAR100_Filter(CIFAR100):
    """CIFAR100 Dataset.
    """

    def __Filter__(self, known):
        datas, targets = np.array(self.data), np.array(self.targets)
        mask, new_targets = [], []
        for i in range(len(targets)):
            if targets[i] in known:
                mask.append(i)
                new_targets.append(known.index(targets[i]))
        self.data, self.targets = np.squeeze(np.take(datas, mask, axis=0)), np.array(new_targets)


class CIFAR100_OSR(object):
    def __init__(self, known,unknown, dataroot='./data/cifar100', debug=False, use_gpu=True, num_workers=0, batch_size=128,
                 img_size=224, shot=True):

        pin_memory = True if use_gpu else False
        self.num_classes = len(known)
        self.known = known
        self.unknown = unknown

        transform,train_transform = get_transforms(img_size)

        trainset = CIFAR100_Filter(root=dataroot, train=True, download=False, transform=train_transform)
        trainset.__Filter__(known=self.known)
        if debug:
            trainset = Subset(trainset, range(min(50, len(trainset))))
        else:
            if shot:
                print(f'CIFAR100_OSR  trainset   shot  is  16  !!!')
                train_indices = sample_shot_per_class(trainset, shot=16)
            trainset = Subset(trainset, train_indices)

        self.train_loader = torch.utils.data.DataLoader(
            trainset, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, pin_memory=pin_memory,
        )

        testset = CIFAR100_Filter(root=dataroot, train=False, download=False, transform=transform)
        testset.__Filter__(known=self.known)
        if debug:
            testset = Subset(testset, range(min(50, len(testset))))
        self.test_loader = torch.utils.data.DataLoader(
            testset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )


        outset = CIFAR100_Filter(root=dataroot, train=False, download=False, transform=transform)
        outset.__Filter__(known=self.unknown)
        if debug:
            outset = Subset(outset, range(min(50, len(outset))))
        self.out_loader = torch.utils.data.DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
