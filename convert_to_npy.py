import os
import cv2
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

# =====================
# 输入路径
# =====================

rgb_dir = "/data2/code2026/Q1/2026-03-07-01/datasets/WHU-CD/train/A"
ir_dir  = "/data2/code2026/Q1/2026-03-07-01/datasets/WHU-CD/train/B"

# 输出
out_dir = "/data2/code2026/Q1/2026-03-07-01/datasets/WHU-CD/train/npy"
os.makedirs(out_dir, exist_ok=True)

# =====================
# 文件列表
# =====================

files = sorted(os.listdir(rgb_dir))
assert files == sorted(os.listdir(ir_dir)), "两个文件夹文件名不一致"

print("总数量:", len(files))


# =====================
# 处理函数
# =====================

def process(name):

    rgb_path = os.path.join(rgb_dir, name)
    ir_path  = os.path.join(ir_dir, name)

    rgb = cv2.imread(rgb_path)
    ir  = cv2.imread(ir_path)

    if rgb is None or ir is None:
        return f"读取失败: {name}"

    if rgb.shape != ir.shape:
        return f"尺寸不一致: {name}"

    img6 = np.concatenate([rgb, ir], axis=2)

    out_name = name.split('.')[0] + ".npy"
    np.save(os.path.join(out_dir, out_name), img6)

    return None


# =====================
# 多进程执行
# =====================

if __name__ == "__main__":

    num_workers = min(16, cpu_count())  # 推荐限制一下
    print("使用进程数:", num_workers)

    with Pool(num_workers) as p:
        results = list(tqdm(p.imap(process, files), total=len(files)))

    # 打印错误
    for r in results:
        if r is not None:
            print(r)