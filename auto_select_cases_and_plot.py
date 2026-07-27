import os
import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

try:
    import rasterio
except ImportError:
    rasterio = None

# =========================
# 路径设置
# =========================
TEST_IMG_DIR = './datasets/test/images'
TEST_LABEL_DIR = './datasets/test/labels'
PRED_ROOT = './datasets/pred_vis'
SAVE_ROOT = './datasets/pred_vis/auto_cases_overlay'
os.makedirs(SAVE_ROOT, exist_ok=True)

# 原图显示波段。若底图发灰，可改成 (3,2,1) 或 (4,3,2)
RGB_BANDS = (2, 1, 0)

# 叠加透明度：越大，黄紫预测越明显；越小，底图越明显
ALPHA = 0.45

# 类别颜色：背景黑，不透水面黄，光伏紫
PALETTE = {
    0: (0, 0, 0),        # background
    1: (255, 255, 0),    # impervious 黄色
    2: (160, 70, 255),   # photovoltaic 紫色
}

# 需要拼图的模型：显示名、文件夹名
MODELS = [
    ('FCN-R18', 'fcn_resnet18'),
    ('U-Net', 'unet'),
    ('PSPNet', 'pspnet'),
    ('DeepLabV3+', 'deeplabv3plus'),
    ('SegFormer', 'segformer'),
    ('PIDNet', 'pidnet'),
    ('DBKNet', 'dbknet'),
]


# =========================
# 工具函数
# =========================
def read_mask(path):
    mask = np.array(Image.open(path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)


def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in PALETTE.items():
        color[mask == cls_id] = rgb
    return color


def read_tif_rgb(img_path, rgb_bands=(2, 1, 0)):
    if rasterio is not None:
        with rasterio.open(img_path) as src:
            arr = src.read([b + 1 for b in rgb_bands]).astype(np.float32)
        arr = np.transpose(arr, (1, 2, 0))
    else:
        import tifffile as tiff
        arr0 = tiff.imread(img_path)
        if arr0.ndim == 3 and arr0.shape[0] <= 10:
            arr0 = np.transpose(arr0, (1, 2, 0))
        arr = arr0[:, :, list(rgb_bands)].astype(np.float32)

    out = np.zeros_like(arr, dtype=np.uint8)

    # 百分位拉伸，避免底图发灰
    for c in range(3):
        band = arr[:, :, c]
        p2, p98 = np.percentile(band, (2, 98))
        if p98 <= p2:
            out[:, :, c] = np.clip(band, 0, 255).astype(np.uint8)
        else:
            band = (band - p2) / (p98 - p2)
            band = np.clip(band, 0, 1) * 255
            out[:, :, c] = band.astype(np.uint8)
    return out


def overlay_mask_on_rgb(rgb, mask, alpha=0.45):
    color = mask_to_color(mask)
    # 背景不叠加，只叠加不透水面和光伏
    target = mask > 0
    out = rgb.copy().astype(np.float32)
    out[target] = out[target] * (1 - alpha) + color[target].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_to_square(img, size=220):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


def calc_road_score(imp_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        imp_mask.astype(np.uint8), connectivity=8
    )
    best = 0.0
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < 15:
            continue
        aspect = max(w / (h + 1e-6), h / (w + 1e-6))
        if aspect >= 4:
            score = aspect * np.sqrt(area)
            best = max(best, score)
    return best


def analyze_label(mask):
    imp = mask == 1
    pv = mask == 2

    imp_ratio = float(imp.mean())
    pv_ratio = float(pv.mean())
    road_score = float(calc_road_score(imp))

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        imp.astype(np.uint8), connectivity=8
    )
    small_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 8 <= area <= 150:
            small_count += 1

    return {
        'imp_ratio': imp_ratio,
        'pv_ratio': pv_ratio,
        'road_score': road_score,
        'small_count': small_count,
        'mixed_score': min(imp_ratio, pv_ratio)
    }


def find_file(folder, stem):
    for ext in ['.png', '.tif', '.tiff', '.jpg', '.jpeg']:
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def choose_one(records, key, reverse=True, cond=None, used=None):
    if used is None:
        used = set()
    candidates = records
    if cond is not None:
        candidates = [r for r in records if cond(r)]
    candidates = sorted(candidates, key=lambda r: r[key], reverse=reverse)
    for r in candidates:
        if r['stem'] not in used:
            used.add(r['stem'])
            return r
    return None


# =========================
# 1. 自动选代表性样本
# =========================
records = []
for fname in sorted(os.listdir(TEST_LABEL_DIR)):
    if not fname.lower().endswith('.png'):
        continue
    stem = os.path.splitext(fname)[0]
    label_path = os.path.join(TEST_LABEL_DIR, fname)
    mask = read_mask(label_path)
    info = analyze_label(mask)
    info['stem'] = stem
    info['label_path'] = label_path
    records.append(info)

if len(records) == 0:
    raise RuntimeError('没有在 ./datasets/test/labels 中找到 png 标签文件。')

used = set()
selected = []

cases = [
    ('Road-like impervious', 'road_score', True, lambda r: r['imp_ratio'] > 0.002 and r['road_score'] > 0),
    ('Dense impervious', 'imp_ratio', True, lambda r: r['imp_ratio'] > 0.02),
    ('Sparse impervious', 'imp_ratio', False, lambda r: 0.002 < r['imp_ratio'] < 0.04),
    ('Dense photovoltaic', 'pv_ratio', True, lambda r: r['pv_ratio'] > 0.02),
    ('PV-IS mixed', 'mixed_score', True, lambda r: r['imp_ratio'] > 0.005 and r['pv_ratio'] > 0.005),
    ('Scattered impervious', 'small_count', True, lambda r: r['imp_ratio'] > 0.003),
]

for case_name, key, reverse, cond in cases:
    item = choose_one(records, key, reverse, cond, used)
    if item is not None:
        item = item.copy()
        item['case_name'] = case_name
        selected.append(item)

# 如果少于6个，就按目标像素多的补齐
if len(selected) < 6:
    for r in sorted(records, key=lambda x: x['imp_ratio'] + x['pv_ratio'], reverse=True):
        if r['stem'] not in used:
            rr = r.copy()
            rr['case_name'] = 'Additional case'
            selected.append(rr)
            used.add(r['stem'])
        if len(selected) >= 6:
            break

# 保存自动选择结果
txt_path = os.path.join(SAVE_ROOT, 'selected_cases.txt')
csv_path = os.path.join(SAVE_ROOT, 'selected_cases_metrics.csv')

with open(txt_path, 'w', encoding='utf-8') as f:
    for r in selected:
        f.write(f"{r['case_name']}\t{r['stem']}\n")

with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['case_name', 'stem', 'imp_ratio', 'pv_ratio', 'road_score', 'small_count', 'mixed_score'])
    for r in selected:
        writer.writerow([
            r['case_name'], r['stem'], r['imp_ratio'], r['pv_ratio'],
            r['road_score'], r['small_count'], r['mixed_score']
        ])

print('自动选出的代表性样本：')
for r in selected:
    print(f"{r['case_name']}: {r['stem']} | IS={r['imp_ratio']:.4f}, PV={r['pv_ratio']:.4f}, road={r['road_score']:.2f}")


# =========================
# 2. 拼接带底图的论文对比图
# =========================
headers = ['Original', 'Ground truth'] + [m[0] for m in MODELS]

nrows = len(selected)
ncols = len(headers)

fig, axes = plt.subplots(nrows, ncols, figsize=(2.05 * ncols, 2.0 * nrows), dpi=220)

if nrows == 1:
    axes = np.expand_dims(axes, axis=0)

for i, case in enumerate(selected):
    stem = case['stem']

    img_path = find_file(TEST_IMG_DIR, stem)
    label_path = find_file(TEST_LABEL_DIR, stem)

    if img_path is None:
        raise FileNotFoundError(f'找不到原图: {stem}')
    if label_path is None:
        raise FileNotFoundError(f'找不到标签: {stem}')

    rgb = read_tif_rgb(img_path, RGB_BANDS)
    gt = read_mask(label_path)

    rgb_show = resize_to_square(rgb, 220)
    gt_overlay = overlay_mask_on_rgb(rgb, gt, ALPHA)
    gt_overlay = resize_to_square(gt_overlay, 220)

    # Original
    axes[i, 0].imshow(rgb_show)
    axes[i, 0].axis('off')
    if i == 0:
        axes[i, 0].set_title('Original', fontsize=8)

    # Ground truth overlay
    axes[i, 1].imshow(gt_overlay)
    axes[i, 1].axis('off')
    if i == 0:
        axes[i, 1].set_title('Ground truth', fontsize=8)

    # 左侧标注样本类型
    axes[i, 0].set_ylabel(case['case_name'], fontsize=7)

    # Models overlay
    for j, (show_name, folder_name) in enumerate(MODELS, start=2):
        pred_path = os.path.join(PRED_ROOT, folder_name, 'index_png', stem + '.png')

        if os.path.exists(pred_path):
            pred = read_mask(pred_path)
            pred_overlay = overlay_mask_on_rgb(rgb, pred, ALPHA)
            pred_overlay = resize_to_square(pred_overlay, 220)
            axes[i, j].imshow(pred_overlay)
        else:
            # 如果 index_png 不存在，就直接读 overlay_png
            overlay_path = os.path.join(PRED_ROOT, folder_name, 'overlay_png', stem + '.png')
            if os.path.exists(overlay_path):
                img = np.array(Image.open(overlay_path).convert('RGB'))
                img = resize_to_square(img, 220)
                axes[i, j].imshow(img)
            else:
                axes[i, j].text(0.5, 0.5, 'Missing', ha='center', va='center', fontsize=8)
        axes[i, j].axis('off')
        if i == 0:
            axes[i, j].set_title(show_name, fontsize=8)

plt.subplots_adjust(wspace=0.03, hspace=0.08)
save_png = os.path.join(SAVE_ROOT, 'qualitative_comparison_overlay.png')
save_pdf = os.path.join(SAVE_ROOT, 'qualitative_comparison_overlay.pdf')

plt.savefig(save_png, bbox_inches='tight', pad_inches=0.03)
plt.savefig(save_pdf, bbox_inches='tight', pad_inches=0.03)
plt.close()

print('\n完成！')
print(f'代表样本列表: {txt_path}')
print(f'样本指标表: {csv_path}')
print(f'带底图对比图 PNG: {save_png}')
print(f'带底图对比图 PDF: {save_pdf}')
