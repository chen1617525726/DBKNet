import os
import argparse
import numpy as np
from PIL import Image
from tqdm import tqdm
import rasterio

from mmseg.apis import init_segmentor, inference_segmentor


# 三分类颜色：背景黑，不透水面黄，光伏紫
PALETTE = {
    0: (0, 0, 0),        # background
    1: (255, 255, 0),    # impervious：黄色
    2: (128, 0, 255)     # photovoltaic：紫色
}


def read_tif_rgb(img_path, rgb_bands=(2, 1, 0)):
    """读取多波段 tif，转成可视化 RGB 底图"""
    with rasterio.open(img_path) as src:
        arr = src.read([b + 1 for b in rgb_bands]).astype(np.float32)

    arr = np.transpose(arr, (1, 2, 0))
    out = np.zeros_like(arr, dtype=np.uint8)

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


def mask_to_color(mask):
    """类别索引图转彩色图"""
    h, w = mask.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)

    for cls_id, color in PALETTE.items():
        out[mask == cls_id] = color

    return out


def blend_overlay(rgb, color_mask, alpha=0.45):
    """原图底图 + 彩色预测结果叠加"""
    rgb = rgb.astype(np.float32)
    color_mask = color_mask.astype(np.float32)
    out = rgb * (1 - alpha) + color_mask * alpha
    out = np.clip(out, 0, 255).astype(np.uint8)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', required=True, help='config路径，例如 ./my_config/unet.py')
    parser.add_argument('--checkpoint', required=True, help='权重路径，例如 ./work_dirs/unet/iter_8000.pth')
    parser.add_argument('--model_name', required=True, help='模型名字，例如 unet')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--test_dir', default='./datasets/test/images')
    parser.add_argument('--save_root', default='./datasets/pred_vis')
    parser.add_argument('--alpha', type=float, default=0.45)
    parser.add_argument('--rgb_bands', nargs=3, type=int, default=[2, 1, 0])
    args = parser.parse_args()

    if not os.path.exists(args.config_path):
        raise FileNotFoundError(f'找不到配置文件: {args.config_path}')

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f'找不到权重文件: {args.checkpoint}')

    if not os.path.exists(args.test_dir):
        raise FileNotFoundError(f'找不到测试影像目录: {args.test_dir}')

    model = init_segmentor(args.config_path, args.checkpoint, device=args.device)

    model_root = os.path.join(args.save_root, args.model_name)
    index_dir = os.path.join(model_root, 'index_png')
    color_dir = os.path.join(model_root, 'color_png')
    overlay_dir = os.path.join(model_root, 'overlay_png')

    os.makedirs(index_dir, exist_ok=True)
    os.makedirs(color_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    file_list = sorted([
        f for f in os.listdir(args.test_dir)
        if f.lower().endswith(('.tif', '.tiff'))
    ])

    print(f'当前模型: {args.model_name}')
    print(f'配置文件: {args.config_path}')
    print(f'权重文件: {args.checkpoint}')
    print(f'测试影像数量: {len(file_list)}')
    print(f'输出目录: {model_root}')

    for file in tqdm(file_list, desc=args.model_name):
        img_path = os.path.join(args.test_dir, file)
        stem = os.path.splitext(file)[0]

        result = inference_segmentor(model, img_path)

        if isinstance(result, (list, tuple)):
            pred = result[0]
        else:
            pred = result

        pred = pred.astype(np.uint8)

        Image.fromarray(pred).save(os.path.join(index_dir, stem + '.png'))

        color_mask = mask_to_color(pred)
        Image.fromarray(color_mask).save(os.path.join(color_dir, stem + '.png'))

        rgb = read_tif_rgb(img_path, tuple(args.rgb_bands))
        overlay = blend_overlay(rgb, color_mask, alpha=args.alpha)
        Image.fromarray(overlay).save(os.path.join(overlay_dir, stem + '.png'))

    print('\n完成！')
    print(f'类别索引图: {index_dir}')
    print(f'彩色分割图: {color_dir}')
    print(f'底图叠加图: {overlay_dir}')


if __name__ == '__main__':
    main()
