import os
import csv
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import rasterio
except ImportError:
    rasterio = None


# =========================
# ·������
# =========================
TEST_IMG_DIR = './datasets/test/images'
TEST_LABEL_DIR = './datasets/test/labels'
PRED_ROOT = './datasets/pred_vis'

# ����ʹ����һ���Զ�ɸѡ����������
SELECTED_TXT_CANDIDATES = [
    './datasets/pred_vis/auto_good_overlay/selected_cases.txt',
    './datasets/pred_vis/auto_cases_overlay/selected_cases.txt',
    './datasets/pred_vis/auto_cases/selected_cases.txt',
]

SAVE_ROOT = './datasets/pred_vis/ppt_tiles'
os.makedirs(SAVE_ROOT, exist_ok=True)

# �����ͼ��ɫ���ԣ��ĳ� (3,2,1) �� (4,3,2)
RGB_BANDS = (2, 1, 0)

# ����͸����
ALPHA = 0.45

# �������ͼƬ��С��PPT���Ƽ� 512 �� 768
OUT_SIZE = 512

# �Ƿ�ͬʱ���ɴ�����汾
SAVE_WITH_TITLE = True

# ��ɫ�����������ӣ���͸ˮ��ƣ������
PALETTE = {
    0: (0, 0, 0),
    1: (255, 255, 0),      # Impervious ��ɫ
    2: (160, 70, 255),     # Photovoltaic ��ɫ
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


# =========================
# ���ߺ���
# =========================
def safe_name(s):
    return (
        s.replace(' ', '_')
         .replace('/', '_')
         .replace('\\', '_')
         .replace(':', '_')
         .replace('+', 'plus')
    )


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


def read_raw_bands(img_path, rgb_bands=(2, 1, 0)):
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


def mask_to_color(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)
    for cls_id, rgb in PALETTE.items():
        color[mask == cls_id] = rgb
    return color


def overlay_mask_on_rgb(rgb, mask, alpha=0.45):
    color = mask_to_color(mask)

    # ֻ����Ŀ����𣬲����ӱ���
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

    bbox = draw.textbbox((0, 0), title, font=font)
    tw = bbox[2] - bbox[0]
    draw.text(((w - tw) // 2, 12), title, fill='black', font=font)

    return np.array(canvas)


def calc_road_score(imp_mask):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        imp_mask.astype(np.uint8), connectivity=8
    )
    best_score = 0.0
    for i in range(1, num_labels):
        x, y, w, h, area = stats[i]
        if area < 15:
            continue
        aspect = max(w / (h + 1e-6), h / (w + 1e-6))
        if aspect >= 4:
            score = aspect * np.sqrt(area)
            best_score = max(best_score, score)
    return best_score


def image_quality_ok(raw):
    valid = np.any(raw > 1, axis=2)
    valid_ratio = valid.mean()
    if valid_ratio < 0.75:
        return False

    rgb = stretch_rgb(raw)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    if gray.mean() < 25:
        return False
    if gray.mean() > 235:
        return False
    if gray.std() < 12:
        return False
    if (gray < 5).mean() > 0.25:
        return False
    if (gray > 250).mean() > 0.25:
        return False

    return True


def analyze_label(mask):
    imp = mask == 1
    pv = mask == 2

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        imp.astype(np.uint8), connectivity=8
    )
    small_count = 0
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 8 <= area <= 150:
            small_count += 1

    return {
        'imp_ratio': float(imp.mean()),
        'pv_ratio': float(pv.mean()),
        'road_score': float(calc_road_score(imp)),
        'small_count': int(small_count),
        'mixed_score': float(min(imp.mean(), pv.mean())),
    }


def choose_one(records, key, reverse=True, cond=None, used=None):
    if used is None:
        used = set()
    candidates = records
    if cond is not None:
        candidates = [r for r in candidates if cond(r)]
    candidates = sorted(candidates, key=lambda r: r[key], reverse=reverse)

    for r in candidates:
        if r['stem'] not in used:
            used.add(r['stem'])
            return r
    return None


def load_selected_from_txt():
    for txt in SELECTED_TXT_CANDIDATES:
        if os.path.exists(txt):
            selected = []
            with open(txt, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        # selected_cases.txt ��ʽһ����: case_name  stem
                        case_name = ' '.join(parts[:-1])
                        stem = parts[-1]
                        selected.append({'case_name': case_name, 'stem': stem})
            if selected:
                print(f'ʹ������ɸѡ�ļ�: {txt}')
                return selected
    return None


def auto_select_cases():
    records = []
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

        mask = read_mask(label_path)
        info = analyze_label(mask)
        info['stem'] = stem
        info['case_name'] = ''
        records.append(info)

    used = set()
    selected = []

    cases = [
        ('Road-like impervious', 'road_score', True,
         lambda r: r['imp_ratio'] > 0.002 and r['road_score'] > 0),

        ('Dense impervious', 'imp_ratio', True,
         lambda r: r['imp_ratio'] > 0.02),

        ('Sparse impervious', 'imp_ratio', False,
         lambda r: 0.002 < r['imp_ratio'] < 0.04),

        ('Dense photovoltaic', 'pv_ratio', True,
         lambda r: r['pv_ratio'] > 0.02),

        ('PV-IS mixed', 'mixed_score', True,
         lambda r: r['imp_ratio'] > 0.005 and r['pv_ratio'] > 0.005),

        ('Scattered impervious', 'small_count', True,
         lambda r: r['imp_ratio'] > 0.003),
    ]

    for case_name, key, reverse, cond in cases:
        item = choose_one(records, key, reverse, cond, used)
        if item is not None:
            selected.append({'case_name': case_name, 'stem': item['stem']})

    return selected


# =========================
# ������
# =========================
selected = load_selected_from_txt()
if selected is None:
    print('û���ҵ����� selected_cases.txt����ʼ�Զ�ɸѡ����...')
    selected = auto_select_cases()

if not selected:
    raise RuntimeError('û��ѡ�������������ǩ��ԭͼ·����')

index_csv = os.path.join(SAVE_ROOT, 'ppt_tile_index.csv')

with open(index_csv, 'w', newline='', encoding='utf-8-sig') as fcsv:
    writer = csv.writer(fcsv)
    writer.writerow(['case_no', 'case_name', 'stem', 'tile_name', 'tile_path'])

    print('\n��ʼ���� PPT ��ͼ tile...')
    for idx, item in enumerate(selected, start=1):
        case_name = safe_name(item['case_name'])
        stem = item['stem']

        img_path = find_file(TEST_IMG_DIR, stem)
        label_path = find_file(TEST_LABEL_DIR, stem)

        if img_path is None or label_path is None:
            print(f'�������Ҳ���ԭͼ���ǩ: {stem}')
            continue

        case_dir = os.path.join(SAVE_ROOT, f'{idx:02d}_{case_name}_{stem}')
        no_title_dir = os.path.join(case_dir, 'no_title')
        with_title_dir = os.path.join(case_dir, 'with_title')
        os.makedirs(no_title_dir, exist_ok=True)
        os.makedirs(with_title_dir, exist_ok=True)

        raw = read_raw_bands(img_path, RGB_BANDS)
        rgb = stretch_rgb(raw)
        gt = read_mask(label_path)

        tiles = []

        # Original
        original = resize_img(rgb, OUT_SIZE)
        tiles.append(('00_Original', 'Original', original))

        # Ground truth
        gt_overlay = overlay_mask_on_rgb(rgb, gt, ALPHA)
        gt_overlay = resize_img(gt_overlay, OUT_SIZE)
        tiles.append(('01_Ground_truth', 'Ground truth', gt_overlay))

        # Models
        for m_i, (show_name, folder_name) in enumerate(MODELS, start=2):
            pred_path = os.path.join(PRED_ROOT, folder_name, 'index_png', stem + '.png')

            if os.path.exists(pred_path):
                pred = read_mask(pred_path)
                pred_overlay = overlay_mask_on_rgb(rgb, pred, ALPHA)
                pred_overlay = resize_img(pred_overlay, OUT_SIZE)
            else:
                pred_overlay = np.ones((OUT_SIZE, OUT_SIZE, 3), dtype=np.uint8) * 240
                cv2.putText(
                    pred_overlay,
                    'Missing',
                    (80, OUT_SIZE // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    3
                )

            tiles.append((f'{m_i:02d}_{safe_name(show_name)}', show_name, pred_overlay))

        # ����ÿ�� tile
        for file_prefix, title, arr in tiles:
            save_no_title = os.path.join(no_title_dir, file_prefix + '.png')
            Image.fromarray(arr).save(save_no_title)
            writer.writerow([idx, item['case_name'], stem, title, save_no_title])

            if SAVE_WITH_TITLE:
                titled = add_title(arr, title)
                save_with_title = os.path.join(with_title_dir, file_prefix + '.png')
                Image.fromarray(titled).save(save_with_title)

        print(f'��� Case {idx}: {item["case_name"]} -> {case_dir}')

print('\nȫ����ɣ�')
print(f'PPT��ͼĿ¼: {SAVE_ROOT}')
print(f'������: {index_csv}')
print('\n����PPT������ʹ��ÿ��case�ļ����µ� no_title ͼƬ�������ֱ�Ӵ�ģ�����֣����� with_title ͼƬ��')
