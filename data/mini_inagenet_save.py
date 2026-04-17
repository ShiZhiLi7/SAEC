import os
import shutil
import random
import pandas as pd
from collections import defaultdict

# =========================
# 路径配置
# =========================
images_dir = r"F:\data\CLIP\mini_imagenet_100\images"          # 原始图片文件夹
train_csv = r"F:\data\CLIP\mini_imagenet_100\train.csv"
val_csv = r"F:\data\CLIP\mini_imagenet_100\val.csv"
test_csv = r"F:\data\CLIP\mini_imagenet_100\test.csv"

output_root = "F:\data\CLIP\mini_imagenet_100_16shot"
train_out = os.path.join(output_root, "train")
test_out = os.path.join(output_root, "test")

# =========================
# 参数
# =========================
shot = 16
test_ratio = 0.2
seed = 42

random.seed(seed)

# =========================
# 工具函数
# =========================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def copy_files(file_list, label, dst_root):
    class_dir = os.path.join(dst_root, label)
    ensure_dir(class_dir)
    copied = 0
    missing = []

    for fname in file_list:
        src = os.path.join(images_dir, fname)
        dst = os.path.join(class_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            missing.append(fname)

    return copied, missing

def group_by_label(df):
    grouped = defaultdict(list)
    for _, row in df.iterrows():
        grouped[row["label"]].append(row["filename"])
    return grouped

# =========================
# 读取 CSV
# =========================
df_train = pd.read_csv(train_csv)
df_val = pd.read_csv(val_csv)
df_test = pd.read_csv(test_csv)

# 清理列名空格
df_train.columns = df_train.columns.str.strip()
df_val.columns = df_val.columns.str.strip()
df_test.columns = df_test.columns.str.strip()

# =========================
# 创建输出目录
# =========================
ensure_dir(output_root)
ensure_dir(train_out)
ensure_dir(test_out)

# =========================
# 1) 处理 train.csv
# train: 每类 16-shot
# test: 从剩余样本里抽 20%
# =========================
train_grouped = group_by_label(df_train)

summary = {
    "train_classes": 0,
    "test_classes_from_train": 0,
    "test_classes_from_val": 0,
    "test_classes_from_test": 0,
    "missing_files": []
}

for label, files in train_grouped.items():
    files = sorted(files)
    random.shuffle(files)

    if len(files) < shot:
        raise ValueError(f"类别 {label} 的图片数 {len(files)} 少于 {shot}，无法做 {shot}-shot 划分。")

    train_shot_files = files[:shot]
    remaining_files = files[shot:]

    num_test_from_remaining = int(len(remaining_files) * test_ratio)
    test_files_from_train_class = remaining_files[:num_test_from_remaining]

    copied, missing = copy_files(train_shot_files, label, train_out)
    summary["missing_files"].extend([(label, x) for x in missing])

    copied, missing = copy_files(test_files_from_train_class, label, test_out)
    summary["missing_files"].extend([(label, x) for x in missing])

summary["train_classes"] = len(train_grouped)
summary["test_classes_from_train"] = len(train_grouped)

# =========================
# 2) 处理 val.csv
# val 里的所有类别全部放到 test
# =========================
val_grouped = group_by_label(df_val)

for label, files in val_grouped.items():
    copied, missing = copy_files(files, label, test_out)
    summary["missing_files"].extend([(label, x) for x in missing])

summary["test_classes_from_val"] = len(val_grouped)

# =========================
# 3) 处理 test.csv
# test 里的所有类别全部放到 test
# =========================
test_grouped = group_by_label(df_test)

for label, files in test_grouped.items():
    copied, missing = copy_files(files, label, test_out)
    summary["missing_files"].extend([(label, x) for x in missing])

summary["test_classes_from_test"] = len(test_grouped)

# =========================
# 4) 输出统计信息
# =========================
print("划分完成")
print(f"train 类别数: {summary['train_classes']}")
print(f"test 中来自 train 的类别数: {summary['test_classes_from_train']}")
print(f"test 中来自 val 的类别数: {summary['test_classes_from_val']}")
print(f"test 中来自 test 的类别数: {summary['test_classes_from_test']}")
print(f"缺失图片数: {len(summary['missing_files'])}")

if summary["missing_files"]:
    print("\n前 20 个缺失文件示例：")
    for item in summary["missing_files"][:20]:
        print(item)