import os
import cv2
import random
import multiprocessing as mp
from tqdm import tqdm

# ======================
# 输入路径
# ======================

image1_folder = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/A"
image2_folder = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/B"
mask_folder   = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/labels"

# ======================
# 输出路径
# ======================

out_img1 = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/A_crop"
out_img2 = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/B_crop"
out_mask = "/data2/code2026/Q1/2026-03-07-01/datasets/XBD/train_full/labels_crop"

os.makedirs(out_img1, exist_ok=True)
os.makedirs(out_img2, exist_ok=True)
os.makedirs(out_mask, exist_ok=True)

# ======================
# 参数
# ======================

resize_size = (512, 512)
crop_size = 256
num_crops = 20000
num_workers = 64


# ======================
# 获取文件列表
# ======================

img_files = sorted(os.listdir(image1_folder))

assert img_files == sorted(os.listdir(image2_folder))
assert img_files == sorted(os.listdir(mask_folder))

print("数据数量:", len(img_files))


# ======================
# 裁剪函数
# ======================

def crop_and_save(task):

    idx, count = task

    random.seed()

    name = img_files[idx]

    img1_path = os.path.join(image1_folder,name)
    img2_path = os.path.join(image2_folder,name)
    mask_path = os.path.join(mask_folder,name)

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    if img1 is None or img2 is None or mask is None:
        return 0

    # resize
    img1 = cv2.resize(img1, resize_size, interpolation=cv2.INTER_LINEAR)
    img2 = cv2.resize(img2, resize_size, interpolation=cv2.INTER_LINEAR)
    mask = cv2.resize(mask, resize_size, interpolation=cv2.INTER_NEAREST)

    h,w = img1.shape[:2]

    if h < crop_size or w < crop_size:
        return 0

    # 同步随机裁剪
    x = random.randint(0, w-crop_size)
    y = random.randint(0, h-crop_size)

    crop1 = img1[y:y+crop_size, x:x+crop_size]
    crop2 = img2[y:y+crop_size, x:x+crop_size]
    cropm = mask[y:y+crop_size, x:x+crop_size]

    # 保存
    cv2.imwrite(os.path.join(out_img1,f"{count:06d}.png"), crop1)
    cv2.imwrite(os.path.join(out_img2,f"{count:06d}.png"), crop2)
    cv2.imwrite(os.path.join(out_mask,f"{count:06d}.png"), cropm)

    return 1


# ======================
# 主函数
# ======================

def main():

    tasks = [(random.randint(0,len(img_files)-1), i) for i in range(num_crops)]

    with mp.Pool(num_workers) as pool:

        with tqdm(total=num_crops) as pbar:

            for r in pool.imap_unordered(crop_and_save, tasks):

                pbar.update(r)


if __name__ == "__main__":
    main()