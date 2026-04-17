
import torch



from torch.utils.data import Subset
from feeder.cifar10 import CIFAR10_Filter
from feeder.cifar100 import CIFAR100_Filter
from feeder.utils import sample_shot_per_class,get_transforms



class CIFAR10_N_OSR(object):
    def __init__(self, known,unknown, dataroot='./data/cifar10',dataroot_c100 = './data/cifar100',debug=True, use_gpu=True, num_workers=0, batch_size=32, img_size=224, shot=True):
        pin_memory = True if use_gpu else False
        self.num_classes = len(known)
        self.known = known
        self.unknown = unknown  # 来自 CIFAR100
        print('Selected Known Labels (CIFAR10): ', self.known)
        print('Selected Unknown Labels (CIFAR100): ', self.unknown)

        transform, train_transform = get_transforms(img_size)
        trainset = CIFAR10_Filter(root=dataroot, train=True, download=False, transform=train_transform)
        trainset.__Filter__(known=self.known)
        if debug:
            trainset = Subset(trainset, range(min(50, len(trainset))))
        else:
            if shot:
                print(f'CIFAR10_N  trainset   shot  is  16  !!!')
                train_indices = sample_shot_per_class(trainset, shot=16)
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

        outset = CIFAR100_Filter(root=dataroot_c100, train=False, download=True, transform=transform)
        outset.__Filter__(known=self.unknown)
        if debug:
            outset = Subset(outset, range(min(50, len(outset))))
        self.out_loader = torch.utils.data.DataLoader(
            outset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers, pin_memory=pin_memory,
        )
