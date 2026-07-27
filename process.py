import os
import random
import rasterio
from rasterio.windows import Window
import numpy as np
import cv2

# ===== 参数 =====
img_path = "/media/lpx/2TB/chenjiaxin/CJ2025.TIF"
mask_path = "/media/lpx/2TB/chenjiaxin/biaoqian4.tif"

out_img_dir = "/media/lpx/2TB/chenjiaxin/2026-04-24-01/datasets/images"
out_mask_dir = "/media/lpx/2TB/chenjiaxin/2026-04-24-01/datasets/labels"

crop_size = 256
num_samples = 10000

os.makedirs(out_img_dir, exist_ok=True)
os.makedirs(out_mask_dir, exist_ok=True)

# ===== 打开数据 =====
with rasterio.open(img_path) as img_ds, rasterio.open(mask_path) as mask_ds:

    assert img_ds.width == mask_ds.width
    assert img_ds.height == mask_ds.height

    H = img_ds.height
    W = img_ds.width

    print(f"影像尺寸: {W} x {H}")
    print(f"影像波段数: {img_ds.count}")

    count = 0   # 成功数量
    attempt = 0 # 尝试次数（防止死循环）

    max_attempts = num_samples * 20  # 安全上限（避免卡死）

    while count < num_samples and attempt < max_attempts:
        attempt += 1

        # ===== 随机窗口 =====
        x = random.randint(0, W - crop_size)
        y = random.randint(0, H - crop_size)
        window = Window(x, y, crop_size, crop_size)

        # ===== 读取 =====
        img_patch = img_ds.read(window=window)
        mask_patch = mask_ds.read(1, window=window)

        # ===== 过滤全背景 =====
        if np.all(mask_patch == 0):
            continue

        # ===== 保存影像 =====
        img_out_path = os.path.join(out_img_dir, f"{count:05d}.tif")

        profile = img_ds.profile
        profile.update({
            "height": crop_size,
            "width": crop_size,
            "transform": rasterio.windows.transform(window, img_ds.transform)
        })

        with rasterio.open(img_out_path, "w", **profile) as dst:
            dst.write(img_patch)

        # ===== 保存标签 =====
        mask_out_path = os.path.join(out_mask_dir, f"{count:05d}.png")
        cv2.imwrite(mask_out_path, mask_patch)

        count += 1

        if count % 1000 == 0:
            print(f"已生成: {count} / {num_samples} (尝试 {attempt})")

    print(f"\n完成！生成 {count} 张，尝试 {attempt} 次")



#import cv2
import numpy as np

# # 读取图片
# image = cv2.imread("/Users/zhangzifan/Downloads/Gemini_Generated_Image_3as9sq3as9sq3as9.png")

# # 找到完全等于 (0,0,0) 的像素
# mask = np.all(image == [0, 0, 0], axis=2)

# # 替换为白色
# image[mask] = [255, 255, 255]

# # 保存
# cv2.imwrite("/Users/zhangzifan/Downloads/output.png", image)