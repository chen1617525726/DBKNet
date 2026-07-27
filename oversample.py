import os
import numpy as np
import cv2
import random
import shutil

# ========== 配置路径 ==========
images_folder = '/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/npy'  # npy 图像
masks_folder  = '/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/labels'  # mask png
output_images_folder = '/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/balanced_npy'
output_masks_folder  = '/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/balanced_labels'

num_classes = 5

os.makedirs(output_images_folder, exist_ok=True)
os.makedirs(output_masks_folder, exist_ok=True)

# ========== Step1: 读取文件列表 ==========
image_files = sorted([f for f in os.listdir(images_folder) if f.endswith('.npy')])
mask_files  = sorted([f for f in os.listdir(masks_folder) if f.endswith('.png')])

assert len(image_files) == len(mask_files), "图像和掩码数量不一致"

# ========== Step2: 先复制原始数据到输出 ==========
for img_file, mask_file in zip(image_files, mask_files):
    shutil.copy(os.path.join(images_folder, img_file), os.path.join(output_images_folder, img_file))
    shutil.copy(os.path.join(masks_folder, mask_file), os.path.join(output_masks_folder, mask_file))

# ========== Step3: 统计类别 ==========
class_counts = [0] * num_classes
class_to_files = {i: [] for i in range(num_classes)}

for mask_file in mask_files:
    mask_path = os.path.join(masks_folder, mask_file)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print("读取失败:", mask_file)
        continue

    unique_classes = np.unique(mask)
    for cls in unique_classes:
        if cls < num_classes:
            class_counts[cls] += 1
            class_to_files[cls].append(mask_file)

max_class_count = max(class_counts)
print("各类别初始样本数:", class_counts)

# ========== Step4: 类别过采样 ==========
for cls, files in class_to_files.items():
    if len(files) == 0:
        print(f"警告: 类别 {cls} 没有样本，跳过该类别。")
        continue

    while class_counts[cls] < max_class_count:
        mask_file_to_copy = random.choice(files)
        img_file_to_copy  = mask_file_to_copy.replace('.png', '.npy')

        src_img_path  = os.path.join(images_folder, img_file_to_copy)
        src_mask_path = os.path.join(masks_folder, mask_file_to_copy)

        dest_img_path  = os.path.join(output_images_folder, f"{cls}_copy_{class_counts[cls]}_{img_file_to_copy}")
        dest_mask_path = os.path.join(output_masks_folder, f"{cls}_copy_{class_counts[cls]}_{mask_file_to_copy}")

        shutil.copy(src_img_path, dest_img_path)
        shutil.copy(src_mask_path, dest_mask_path)

        class_counts[cls] += 1

# ========== Step5: 打印结果 ==========
print("过采样完成，各类别样本数量如下：")
for i, count in enumerate(class_counts):
    print(f"类别 {i}: {count} 个样本")