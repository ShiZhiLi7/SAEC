import os
import os.path as osp
import numpy as np
import pickle
from typing import List, Tuple, Any
import pandas as pd


def get_imagenet_21K_name_map(ids_path='data/imagenet21k_wordnet_ids.txt',
                          lemmas_path='data/imagenet21k_wordnet_lemmas.txt'):
    """
    读取 ImageNet21k 的 ID 和 Lemmas 文件，返回 {id: name} 的映射字典。

    处理逻辑：
    1. 去除换行符。
    2. Lemmas 文件中一行可能有多个同义词（如 "organism, being"），通常只取第一个。
    3. 将下划线 "_" 替换为空格 " "（如 "golf_course" -> "golf course"），更适合 CLIP。
    """

    # 1. 读取 IDs
    if not os.path.exists(ids_path):
        raise FileNotFoundError(f"找不到文件: {ids_path}")

    with open(ids_path, 'r', encoding='utf-8') as f:
        ids_list = [line.strip() for line in f.readlines()]

    # 2. 读取 Names (Lemmas)
    if not os.path.exists(lemmas_path):
        raise FileNotFoundError(f"找不到文件: {lemmas_path}")

    with open(lemmas_path, 'r', encoding='utf-8') as f:
        name_list = []
        for line in f:
            line = line.strip()
            if not line:
                name_list.append("unknown")  # 防止空行
                continue

            # 逻辑：取逗号前的第一个词，并把下划线换成空格
            # 例如: "golf_course, links_course" -> "golf course"
            main_name = line.split(',')[0]
            clean_name = main_name.replace('_', ' ')
            name_list.append(clean_name)

    # 3. 校验长度
    if len(ids_list) != len(name_list):
        print(f"[Warning] ID数量 ({len(ids_list)}) 与 名称数量 ({len(name_list)}) 不一致！")

    # 4. 生成字典
    mapping = dict(zip(ids_list, name_list))

    print(f"[Map] 成功加载 {len(mapping)} 个类别映射。")
    return mapping


def get_tiny_imagenet_map(data_root):
    words_path = osp.join(data_root,'tiny-imagenet-200', 'words.txt')
    # 2. 构建 wnid -> word 映射
    word_map = {}
    with open(words_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                word_map[parts[0]] = parts[1]
    return word_map


def get_dataset_class_names(
        dataset_name: str,
        dataroot: str = None,
        seed: int = 42) -> Tuple[List[int], List[int], List[str], List[str], List[str]]:

    # 定义 CIFAR-10 类别名 (供复用)
    c10_classes = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]

    # 定义 CIFAR-100 类别名 (供复用)
    c100_classes = [
        'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle',
        'bicycle', 'bottle', 'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel',
        'can', 'castle', 'caterpillar', 'cattle', 'chair', 'chimpanzee', 'clock',
        'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
        'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster',
        'house', 'kangaroo', 'keyboard', 'lamp', 'lawn_mower', 'leopard', 'lion',
        'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain', 'mouse',
        'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear',
        'pickup_truck', 'pine_tree', 'plain', 'plate', 'poppy', 'porcupine',
        'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket', 'rose',
        'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake',
        'spider', 'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table',
        'tank', 'telephone', 'television', 'tiger', 'tractor', 'train', 'trout',
        'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman',
        'worm'
    ]

    # 仅当不使用全局种子时，才单独设置CIFAR100的采样种子（避免重复设置导致随机数偏移）
    rng = np.random.RandomState(seed)

    # CIFAR-10 配置
    if dataset_name == 'cifar10':
        # 论文设置: 6个已知，4个未知
        n_known = 6
        num_classes = 10

        # 生成固定排列
        perm = rng.permutation(num_classes).tolist()
        known = perm[:n_known]
        unknown = perm[n_known:]

        known_name = [c10_classes[i] for i in known]
        unknow_name = [c10_classes[i] for i in unknown]

    elif dataset_name == 'cifar100':

        # 【修正】论文设置: 20个已知，80个未知
        # 原代码是50，这里必须改回20才能和论文对比
        n_known = 20
        num_classes = 100

        # 生成固定排列
        perm = rng.permutation(num_classes).tolist()
        known = perm[:n_known]
        unknown = perm[n_known:]

        known_name = [c100_classes[i] for i in known]
        unknow_name = [c100_classes[i] for i in unknown]

    elif dataset_name in ['cifar10_10', 'cifar10_50']:
        # 论文  设置:
        # Known: 来自 CIFAR-10 的 10 个类
        # Unknown: 来自 CIFAR-100 的 N (10 or 50) 个类

        # 1. 选取 Known (CIFAR-10)
        n_known = 4
        perm_c10 = rng.permutation(10).tolist()
        known = perm_c10[:n_known]
        known_name = [c10_classes[i] for i in known]

        # 2. 选取 Unknown (CIFAR-100)
        n_unknown = 10 if dataset_name == 'cifar10_10' else 50
        perm_c100 = rng.permutation(100).tolist()
        unknown = perm_c100[:n_unknown]
        unknow_name = [c100_classes[i] for i in unknown]

    # ================= TinyImageNet-200 =================
    elif dataset_name == 'tiny_imagenet_200':

        # 论文设置: 20个已知，180个未知
        n_known = 20

        train_path = osp.join(dataroot, 'tiny-imagenet-200', 'train')
        folder_names = [d.name for d in os.scandir(train_path) if d.is_dir()]


        perm = rng.permutation(folder_names).tolist()
        # 生成固定排列
        known = perm[:n_known]
        # 应该是180
        unknown = perm[n_known:]
        word_map = get_tiny_imagenet_map(dataroot)


        known_name = [word_map[i] for i in known]
        unknow_name = [word_map[i] for i in unknown]
    elif dataset_name == 'tiny_imagenet_200_H':

        # 论文设置: 20个已知，180个未知
        n_known = 40

        train_path = osp.join(dataroot, 'tiny-imagenet-200', 'train')
        folder_names = [d.name for d in os.scandir(train_path) if d.is_dir()]


        perm = rng.permutation(folder_names).tolist()
        # 生成固定排列
        known = perm[:n_known]
        # 应该是180
        unknown = perm[n_known:]
        word_map = get_tiny_imagenet_map(dataroot)


        known_name = [word_map[i] for i in known]
        unknow_name = [word_map[i] for i in unknown]

    elif dataset_name == 'mini_imagenet_100':

        train_file_path = osp.join(dataroot, 'mini_imagenet_100', 'train.csv')
        test1_file_path = osp.join(dataroot, 'mini_imagenet_100', 'test.csv')
        test2_file_path = osp.join(dataroot, 'mini_imagenet_100', 'val.csv')


        train_df = pd.read_csv(train_file_path)
        train_label_series = train_df['label']
        train_categories = train_label_series.nunique()  # 核心：统计不重复值的数量
        # 可选：获取所有类别名称
        # 64类
        train_category_names = train_label_series.unique().tolist()

        test_df = pd.read_csv(test1_file_path)
        test_label_series = test_df['label']
        test_categories = test_label_series.nunique()
        test_category_names = test_label_series.unique().tolist()

        val_df = pd.read_csv(test2_file_path)
        val_label_series = val_df['label']
        val_categories = val_label_series.nunique()
        val_category_names = val_label_series.unique().tolist()


        known = train_category_names

        unknown = test_category_names + val_category_names

        word_map = get_imagenet_21K_name_map()

        known_name = [word_map[i] for i in known]
        unknow_name = [word_map[i] for i in unknown]
    elif dataset_name == 'tiered_imagenet_608':

        # 351
        train_path = osp.join(dataroot, 'tiered-imagenet-608', 'train')
        known = [d.name for d in os.scandir(train_path) if d.is_dir()]

        test_path = osp.join(dataroot, 'tiered-imagenet-608', 'new_test')
        unknown = [d.name for d in os.scandir(test_path) if d.is_dir()]

        word_map = get_imagenet_21K_name_map()

        known_name = [word_map[i] for i in known]
        unknow_name = [word_map[i] for i in unknown]
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")

    if dataset_name in ['cifar10','cifar100','cifar10_10', 'cifar10_50','tiny_imagenet_200']:
        with open("./data/osr_1000_class_name_lst.pkl", "rb") as f:
            target_class_names = pickle.load(f)

    else:

        with open("./data/osr_1000_class_name_lst.pkl", "rb") as f:
            target_class_names = pickle.load(f)


    return known, unknown, known_name, unknow_name,target_class_names




def load_classes_name(path):
    txt = open(path, 'r')
    lines = txt.readlines()
    label_list = []
    for line in lines:
        if line.endswith('\n'):
            label_ = line.split(': ')[1][1:-3]
        else:
            label_ = line.split(': ')[1][1:-2]
        label_list.append(label_)
    return label_list



def open_word_access(open_words_num,path):

    label_list = load_classes_name(osp.join(path,'imagenet1000_clsidx_to_labels.txt'))
    # Load splits
    with open(osp.join(path,'imagenet_osr_splits_winter21.txt'), 'rb') as handle:
        precomputed_info = pickle.load(handle)

    osr_wnids_easy = precomputed_info['easy_i21k_classes']
    osr_wnids_hard = precomputed_info['hard_i21k_classes']
    osr_winds = []
    osr_winds.extend(osr_wnids_easy)
    osr_winds.extend(osr_wnids_hard)


    txt = open(osp.join(path,'imagenet21k_wordnet_ids.txt'), 'r')
    lines = txt.readlines()
    ids_list = []
    for line in lines:
        if line.endswith('\n'):
            ids = line[:-1]
        else:
            ids = line
        ids_list.append(ids)

    txt = open(osp.join(path,'imagenet21k_wordnet_lemmas.txt'), 'r')
    lines = txt.readlines()
    open_list = []
    for line in lines:
        if line.endswith('\n'):
            lem = line[:-1]
        else:
            lem = line
        open_list.append(lem)

    open_name_list = []
    for i in range(len(ids_list)):
        a = 1
        for unit in osr_winds:
            if unit == ids_list[i]:
                # print(ids_list[i])
                a = 0
        if a == 1:
            open_name_list.append(open_list[i])

    label_unit_list = []

    for unit in label_list:
        for u in unit.split(', '):
            label_unit_list.append(u)

    select_open_list = []
    for unit in open_name_list:
        a = 1
        for u in unit.split(', '):
            if u in set(label_unit_list):
                a = 0
                # print(u)
        if a == 1:
            select_open_list.append(unit)
    select_open_list = np.array(select_open_list)

    if open_words_num == 0:
        select_open_list = select_open_list
    else:
        select_open_list = np.random.choice(select_open_list, open_words_num, replace=False)
    open_list = (select_open_list).tolist()
    save_path = osp.join(path,'osr_1000_class_name_lst.pkl')
    with open(save_path, 'wb') as f:
        # protocol=4：兼容Python3.4+，兼顾速度和兼容性；protocol=5（Python3.8+）效率更高
        pickle.dump(open_list, f, protocol=4)
    print(f"列表已成功保存到：{save_path}（共{len(open_list)}个元素）")
    return

if __name__ == '__main__':
    open_word_access(1000)