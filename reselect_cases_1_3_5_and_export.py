import os
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import rasterio
except ImportError:
    rasterio = None

TEST_IMG_DIR = './datasets/test/images'
TEST_LABEL_DIR = './datasets/test/labels'
PRED_ROOT = './datasets/pred_vis'
SAVE_ROOT = './datasets/pred_vis/ppt_tiles_fixed_v2'
os.makedirs(SAVE_ROOT, exist_ok=True)

RGB_BANDS = (2, 1, 0)   # 用 6 波段中的 RGB 近似显示
ALPHA = 0.45
OUT_SIZE = 512

PALETTE = {
    0: (0, 0, 0),          # 背景 黑
    1: (255, 255, 0),      # 不透水面 黄
    2: (160, 70, 255),     # 光伏 紫
}

MODELS = [
    ('FCN-R18', 'fcn_resnet18'),
    ('U-Net', 'unet'),
    ('PSPNet', 'pspnet'),
    ('DeepLabV3plus', 'deeplabv3plus'),
    ('SegFormer', 'segformer'),
    ('PIDNet', 'pidnet'),
    ('DBKNet', 'dbknet'),
]

def safe_name(s):
    return s.replace(' ', '_').replace('/', '_').replace('\\', '_').replace('+', 'plus')

def find_file(folder, stem):
    for ext in ['.tif', '.tiff', '.png', '.jpg', '.jpeg']:
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None

def read_mask(path):
    mask = np.array(Image.open(path))
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return mask.astype(np.uint8)

def read_raw_bands(img_path, bands=(2,1,0)):
    if rasterio is not None:
        with rasterio.open(img_path) as src:
            arr = src.read([b + 1 for b in bands]).astype(np.float32)
        arr = np.transpose(arr, (1,2,0))
    else:
        import tifffile as tiff
        arr0 = tiff.imread(img_path)
        if arr0.ndim == 3 and arr0.shape[0] <= 10:
            arr0 = np.transpose(arr0, (1,2,0))
        arr = arr0[:, :, list(bands)].astype(np.float32)
    return arr

def stretch_rgb(raw):
    out = np.zeros_like(raw, dtype=np.uint8)
    for c in range(3):
        band = raw[:, :, c]
        valid = band[np.isfinite(band)]
        if valid.size == 0:
            continue
        p2, p98 = np.percentile(valid, (2, 98))
        if p98 <= p2:
            out[:, :, c] = 0
        else:
            b = (band - p2) / (p98 - p2)
            b = np.clip(b, 0, 1) * 255
            out[:, :, c] = b.astype(np.uint8)
    return out

def image_quality_ok(raw):
    rgb = stretch_rgb(raw)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    black_ratio = (gray < 10).mean()
    white_ratio = (gray > 245).mean()
    std_val = gray.std()
    mean_val = gray.mean()

    if black_ratio > 0.18:
        return False
    if white_ratio > 0.18:
        return False
    if std_val < 18:
        return False
    if mean_val < 35 or mean_val > 220:
        return False
    return True

def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in PALETTE.items():
        color[mask == cls_id] = rgb
    return color

def overlay_mask_on_rgb(rgb, mask, alpha=0.45):
    color = mask_to_color(mask)
    target = mask > 0
    out = rgb.copy().astype(np.float32)
    out[target] = out[target] * (1 - alpha) + color[target].astype(np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)

def resize_img(img, size=512):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)

def add_title(img, title, title_h=58):
    pil = Image.fromarray(img)
    w, h = pil.size
    canvas = Image.new('RGB', (w, h + title_h), 'white')
    canvas.paste(pil, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 30)
    except:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0,0), title, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((w - tw)//2, 12), title, fill='black', font=font)
    return np.array(canvas)

def component_stats(binary):
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    areas = []
    boxes = []
    for i in range(1, num):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 10:
            areas.append(area)
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            boxes.append((x, y, w, h))
    return areas, boxes

def get_case_scores(mask):
    imp = (mask == 1).astype(np.uint8)
    pv = (mask == 2).astype(np.uint8)

    h, w = mask.shape
    imp_ratio = imp.mean()
    pv_ratio = pv.mean()

    # 不透水面连通域
    areas, boxes = component_stats(imp)

    # 稀疏程度：小斑块多、面积比低
    small_count = sum([1 for a in areas if a < 120])
    large_count = sum([1 for a in areas if a >= 120])

    # “像道路一样”：细长、跨越范围较大、厚度较小
    if imp.sum() > 0:
        dist = cv2.distanceTransform(imp, cv2.DIST_L2, 3)
        mean_thick = dist[imp > 0].mean()
        ys, xs = np.where(imp > 0)
        cover_x = len(np.unique(xs)) / w
        cover_y = len(np.unique(ys)) / h
    else:
        mean_thick = 999
        cover_x = 0
        cover_y = 0

    elong_scores = []
    for (x, y, bw, bh) in boxes:
        mn = max(1, min(bw, bh))
        mx = max(bw, bh)
        elong_scores.append(mx / mn)
    max_elong = max(elong_scores) if len(elong_scores) > 0 else 0

    road_score = (
        (1.0 / (mean_thick + 1e-6)) * 2.0 +
        max(cover_x, cover_y) * 2.0 +
        min(max_elong / 12.0, 1.5) +
        min(len(areas) / 20.0, 1.0)
    )

    sparse_score = (
        (0.03 - imp_ratio if imp_ratio < 0.03 else 0) * 30.0 +
        min(small_count / 15.0, 1.5) +
        (0.2 if pv_ratio < 0.01 else -0.5)
    )

    mixed_score = min(imp_ratio, pv_ratio) * 100.0

    return {
        'imp_ratio': imp_ratio,
        'pv_ratio': pv_ratio,
        'small_count': small_count,
        'large_count': large_count,
        'mean_thick': float(mean_thick),
        'cover_x': float(cover_x),
        'cover_y': float(cover_y),
        'max_elong': float(max_elong),
        'road_score': float(road_score),
        'sparse_score': float(sparse_score),
        'mixed_score': float(mixed_score),
    }

def load_selected():
    cand_files = [
        './datasets/pred_vis/ppt_tiles_fixed/selected_cases_fixed.txt',
        './datasets/pred_vis/ppt_tiles/selected_cases_fixed.txt',
        './datasets/pred_vis/auto_good_overlay/selected_cases.txt',
        './datasets/pred_vis/auto_cases_overlay/selected_cases.txt',
    ]
    selected = []
    for txt in cand_files:
        if os.path.exists(txt):
            with open(txt, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if '\t' in line:
                        case_name, stem = line.split('\t')
                    else:
                        parts = line.split()
                        case_name = ' '.join(parts[:-1])
                        stem = parts[-1]
                    selected.append({'case_name': case_name, 'stem': stem})
            if len(selected) > 0:
                print('读取已有样本列表:', txt)
                return selected
    raise RuntimeError('未找到 selected_cases.txt / selected_cases_fixed.txt')

def collect_candidates():
    items = []
    for fname in sorted(os.listdir(TEST_LABEL_DIR)):
        if not fname.lower().endswith('.png'):
            continue

        stem = os.path.splitext(fname)[0]
        img_path = find_file(TEST_IMG_DIR, stem)
        label_path = os.path.join(TEST_LABEL_DIR, fname)
        if img_path is None:
            continue

        try:
            raw = read_raw_bands(img_path, RGB_BANDS)
        except Exception:
            continue

        if not image_quality_ok(raw):
            continue

        try:
            mask = read_mask(label_path)
            s = get_case_scores(mask)
        except Exception:
            continue

        items.append({
            'stem': stem,
            'img_path': img_path,
            'label_path': label_path,
            **s
        })
    return items

def choose_best(candidates, mode, exclude_stems):
    valid = []
    for c in candidates:
        if c['stem'] in exclude_stems:
            continue

        imp_ratio = c['imp_ratio']
        pv_ratio = c['pv_ratio']

        if mode == 'road':
            # 道路样：不透水面不能太多，也不能完全没有；光伏尽量少
            if 0.004 <= imp_ratio <= 0.08 and pv_ratio <= 0.02 and c['mean_thick'] <= 2.8 and max(c['cover_x'], c['cover_y']) >= 0.18:
                valid.append(c)

        elif mode == 'sparse':
            # 稀疏不透水面：低占比、小斑块多
            if 0.001 <= imp_ratio <= 0.025 and pv_ratio <= 0.01 and c['small_count'] >= 2:
                valid.append(c)

        elif mode == 'mixed':
            # 光伏+不透水面混合
            if imp_ratio >= 0.006 and pv_ratio >= 0.006:
                valid.append(c)

    if len(valid) == 0:
        return None

    if mode == 'road':
        valid = sorted(valid, key=lambda x: x['road_score'], reverse=True)
    elif mode == 'sparse':
        valid = sorted(valid, key=lambda x: x['sparse_score'], reverse=True)
    elif mode == 'mixed':
        valid = sorted(valid, key=lambda x: x['mixed_score'], reverse=True)

    return valid[0]

def export_cases(selected):
    index_csv = os.path.join(SAVE_ROOT, 'ppt_tile_index.csv')

    with open(index_csv, 'w', newline='', encoding='utf-8-sig') as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(['case_no', 'case_name', 'stem', 'tile_name', 'tile_path'])

        for idx, item in enumerate(selected, start=1):
            case_name = safe_name(item['case_name'])
            stem = item['stem']

            img_path = find_file(TEST_IMG_DIR, stem)
            label_path = find_file(TEST_LABEL_DIR, stem)

            if img_path is None or label_path is None:
                print('跳过，找不到原图或标签:', stem)
                continue

            raw = read_raw_bands(img_path, RGB_BANDS)
            rgb = stretch_rgb(raw)
            gt = read_mask(label_path)

            case_dir = os.path.join(SAVE_ROOT, f'{idx:02d}_{case_name}_{stem}')
            no_title_dir = os.path.join(case_dir, 'no_title')
            with_title_dir = os.path.join(case_dir, 'with_title')
            os.makedirs(no_title_dir, exist_ok=True)
            os.makedirs(with_title_dir, exist_ok=True)

            tiles = []

            original = resize_img(rgb, OUT_SIZE)
            tiles.append(('00_Original', 'Original', original))

            gt_overlay = overlay_mask_on_rgb(rgb, gt, ALPHA)
            gt_overlay = resize_img(gt_overlay, OUT_SIZE)
            tiles.append(('01_Ground_truth', 'Ground truth', gt_overlay))

            for m_i, (show_name, folder_name) in enumerate(MODELS, start=2):
                pred_path = os.path.join(PRED_ROOT, folder_name, 'index_png', stem + '.png')
                if os.path.exists(pred_path):
                    pred = read_mask(pred_path)
                    pred_overlay = overlay_mask_on_rgb(rgb, pred, ALPHA)
                    pred_overlay = resize_img(pred_overlay, OUT_SIZE)
                else:
                    pred_overlay = np.ones((OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8) * 240
                    cv2.putText(pred_overlay, 'Missing', (80, OUT_SIZE // 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                tiles.append((f'{m_i:02d}_{safe_name(show_name)}', show_name, pred_overlay))

            for file_prefix, title, arr in tiles:
                save_no_title = os.path.join(no_title_dir, file_prefix + '.png')
                Image.fromarray(arr).save(save_no_title)
                writer.writerow([idx, item['case_name'], stem, title, save_no_title])

                titled = add_title(arr, title)
                save_with_title = os.path.join(with_title_dir, file_prefix + '.png')
                Image.fromarray(titled).save(save_with_title)

            print(f'完成 Case {idx}: {item["case_name"]} -> {case_dir}')

    save_txt = os.path.join(SAVE_ROOT, 'selected_cases_fixed_v2.txt')
    with open(save_txt, 'w', encoding='utf-8') as f:
        for item in selected:
            f.write(f"{item['case_name']}\t{item['stem']}\n")

    print('\n全部完成！')
    print('导出目录:', SAVE_ROOT)
    print('样本列表:', save_txt)
    print('索引表:', index_csv)

# -------------------- 主流程 --------------------
selected = load_selected()
candidates = collect_candidates()

# 原有样本中，除了要替换的 1/3/5，其他先保留
new_selected = []
for item in selected:
    name = item['case_name'].lower()
    if ('road' in name) or ('sparse' in name) or ('mixed' in name) or ('pv-is' in name):
        continue
    new_selected.append(item)

used = set([x['stem'] for x in new_selected])

case1 = choose_best(candidates, 'road', used)
if case1 is None:
    raise RuntimeError('没有找到合适的 Road-like impervious 样本')
used.add(case1['stem'])

case3 = choose_best(candidates, 'sparse', used)
if case3 is None:
    raise RuntimeError('没有找到合适的 Sparse impervious 样本')
used.add(case3['stem'])

case5 = choose_best(candidates, 'mixed', used)
if case5 is None:
    raise RuntimeError('没有找到合适的 PV-IS mixed 样本')
used.add(case5['stem'])

print('\n重新筛选结果：')
print('01 Road-like impervious ->', case1['stem'], 'imp=', round(case1['imp_ratio'], 4), 'pv=', round(case1['pv_ratio'], 4), 'road_score=', round(case1['road_score'], 3))
print('03 Sparse impervious    ->', case3['stem'], 'imp=', round(case3['imp_ratio'], 4), 'pv=', round(case3['pv_ratio'], 4), 'sparse_score=', round(case3['sparse_score'], 3))
print('05 PV-IS mixed          ->', case5['stem'], 'imp=', round(case5['imp_ratio'], 4), 'pv=', round(case5['pv_ratio'], 4), 'mixed_score=', round(case5['mixed_score'], 3))

# 重新按固定顺序组装
final_selected = [
    {'case_name': 'Road-like impervious', 'stem': case1['stem']},
]

# 找原来的 Dense impervious
found_dense_imp = None
found_dense_pv = None
found_scattered = None
for item in selected:
    lname = item['case_name'].lower()
    if 'dense impervious' in lname:
        found_dense_imp = item
    elif 'dense photovoltaic' in lname:
        found_dense_pv = item
    elif 'scattered impervious' in lname:
        found_scattered = item

if found_dense_imp is None:
    raise RuntimeError('没找到原来的 Dense impervious 样本')
if found_dense_pv is None:
    raise RuntimeError('没找到原来的 Dense photovoltaic 样本')
if found_scattered is None:
    raise RuntimeError('没找到原来的 Scattered impervious 样本')

final_selected.append(found_dense_imp)
final_selected.append({'case_name': 'Sparse impervious', 'stem': case3['stem']})
final_selected.append(found_dense_pv)
final_selected.append({'case_name': 'PV-IS mixed', 'stem': case5['stem']})
final_selected.append(found_scattered)

export_cases(final_selected)
