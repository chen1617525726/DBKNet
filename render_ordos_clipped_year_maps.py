import os
import numpy as np
import rasterio
import geopandas as gpd
from rasterio.features import geometry_window, geometry_mask
from rasterio.enums import Resampling
from affine import Affine
from PIL import Image, ImageDraw, ImageFont
import cv2

# =========================
# 路径设置
# =========================
BOUNDARY_PATH = "/media/lpx/2TB/chenjiaxin/行政区划/eeds.shp"

IMAGE_DIR = "./datasets/year_images"
PRED_DIR = "./outputs/year_generalization_2014_2025/pred_tif"

OUT_DIR = "./outputs/year_generalization_2014_2025/ordos_clipped_maps"

YEARS = [2014, 2018, 2021, 2025]

# 你的6波段栈一般用 3,2,1 作为RGB显示，注意这里是1-based波段编号
RGB_BANDS = (3, 2, 1)

# 输出预览最大边长，论文图够用，不会读完整大图导致内存太大
MAX_SIZE = 2600

# =========================
# 颜色设置
# =========================
# 行政区外：白色
COLOR_OUTSIDE = np.array([255, 255, 255], dtype=np.uint8)

# 行政区内背景：浅灰
COLOR_BACKGROUND = np.array([245, 245, 245], dtype=np.uint8)

# 不透水面：亮黄色
COLOR_IMPERVIOUS = np.array([255, 204, 0], dtype=np.uint8)

# 光伏：亮紫色
COLOR_PHOTOVOLTAIC = np.array([170, 40, 220], dtype=np.uint8)

# 叠加透明度，越大越醒目
ALPHA_IS = 0.82
ALPHA_PV = 0.85


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def find_year_image(year):
    names = [
        f"{year}.tif", f"{year}.TIF",
        f"{year}.tiff", f"{year}.TIFF"
    ]
    for name in names:
        p = os.path.join(IMAGE_DIR, name)
        if os.path.exists(p):
            return p

    for f in os.listdir(IMAGE_DIR):
        if str(year) in f and f.lower().endswith((".tif", ".tiff")):
            return os.path.join(IMAGE_DIR, f)

    raise FileNotFoundError(f"找不到 {year} 年原始影像，请检查 {IMAGE_DIR}")


def get_geoms_for_raster(boundary_gdf, raster_path):
    with rasterio.open(raster_path) as src:
        gdf = boundary_gdf.to_crs(src.crs)
        geoms = [geom for geom in gdf.geometry if geom is not None]
    return geoms


def calc_preview_shape(window, max_size=2600):
    h = int(window.height)
    w = int(window.width)
    scale = max(h, w) / max_size if max(h, w) > max_size else 1.0
    out_h = max(1, int(h / scale))
    out_w = max(1, int(w / scale))
    return out_h, out_w


def read_clipped_preview(src_path, geoms, indexes, resampling, max_size=2600):
    """
    高效读取行政区外接矩形范围，并下采样到预览尺寸。
    返回：
    arr: H W C 或 H W
    inside_mask: H W, True 表示行政区内
    """
    with rasterio.open(src_path) as src:
        window = geometry_window(src, geoms, pad_x=0, pad_y=0)
        out_h, out_w = calc_preview_shape(window, max_size)

        win_transform = src.window_transform(window)
        out_transform = win_transform * Affine.scale(window.width / out_w, window.height / out_h)

        inside_mask = geometry_mask(
            geoms,
            out_shape=(out_h, out_w),
            transform=out_transform,
            invert=True
        )

        arr = src.read(
            indexes,
            window=window,
            out_shape=(len(indexes) if isinstance(indexes, (list, tuple)) else out_h, out_h, out_w)
            if isinstance(indexes, (list, tuple)) else (out_h, out_w),
            resampling=resampling
        )

    if isinstance(indexes, (list, tuple)):
        arr = np.transpose(arr, (1, 2, 0))
    return arr, inside_mask


def stretch_rgb(rgb, inside_mask):
    rgb = rgb.astype(np.float32)
    out = np.zeros_like(rgb, dtype=np.uint8)

    for c in range(3):
        band = rgb[:, :, c]
        valid = inside_mask & np.isfinite(band)

        if valid.sum() < 10:
            out[:, :, c] = 255
            continue

        vals = band[valid]
        p2, p98 = np.percentile(vals, [2, 98])

        if p98 <= p2:
            stretched = np.clip(band, 0, 255)
        else:
            stretched = (band - p2) / (p98 - p2)
            stretched = np.clip(stretched, 0, 1)

            # 轻微增强对比度
            stretched = np.power(stretched, 0.85) * 255

        out[:, :, c] = stretched.astype(np.uint8)

    # 行政区外设为白色
    out[~inside_mask] = COLOR_OUTSIDE
    return out


def render_color_only(pred, inside_mask):
    """
    无底图版本：
    行政区外白色，背景浅灰，不透水面黄，光伏紫
    """
    h, w = pred.shape
    out = np.ones((h, w, 3), dtype=np.uint8) * 255

    out[inside_mask] = COLOR_BACKGROUND
    out[(pred == 1) & inside_mask] = COLOR_IMPERVIOUS
    out[(pred == 2) & inside_mask] = COLOR_PHOTOVOLTAIC

    return out


def render_overlay(rgb, pred, inside_mask):
    """
    带底图版本：
    行政区外白色，行政区内底图适当变亮/变淡，目标强叠加
    """
    out = np.ones_like(rgb, dtype=np.uint8) * 255

    base = rgb.copy().astype(np.float32)

    # 底图略微提亮，避免不透水面和光伏不明显
    base[inside_mask] = base[inside_mask] * 0.78 + 255 * 0.22
    base = np.clip(base, 0, 255).astype(np.uint8)

    out[inside_mask] = base[inside_mask]

    is_mask = (pred == 1) & inside_mask
    pv_mask = (pred == 2) & inside_mask

    out[is_mask] = (
        out[is_mask].astype(np.float32) * (1 - ALPHA_IS)
        + COLOR_IMPERVIOUS.astype(np.float32) * ALPHA_IS
    ).astype(np.uint8)

    out[pv_mask] = (
        out[pv_mask].astype(np.float32) * (1 - ALPHA_PV)
        + COLOR_PHOTOVOLTAIC.astype(np.float32) * ALPHA_PV
    ).astype(np.uint8)

    return out


def resize_to_same(img, target_shape):
    h, w = target_shape
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)


def add_legend(draw, x, y, font):
    box = 26
    gap = 12

    items = [
        ("Background", tuple(COLOR_BACKGROUND.tolist())),
        ("Impervious surface", tuple(COLOR_IMPERVIOUS.tolist())),
        ("Photovoltaic", tuple(COLOR_PHOTOVOLTAIC.tolist())),
    ]

    cur_x = x
    for label, color in items:
        draw.rectangle([cur_x, y, cur_x + box, y + box], fill=color, outline=(80, 80, 80))
        draw.text((cur_x + box + 8, y + 2), label, fill=(0, 0, 0), font=font)
        cur_x += box + 8 + len(label) * 10 + gap


def make_horizontal_panel(years, image_paths, save_path, title):
    tile_w, tile_h = 520, 420
    header_h = 60
    legend_h = 70
    margin = 25

    canvas_w = len(years) * tile_w + margin * 2
    canvas_h = header_h + tile_h + legend_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    try:
        font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        font_year = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        font_legend = ImageFont.truetype("DejaVuSans.ttf", 18)
    except:
        font_title = ImageFont.load_default()
        font_year = ImageFont.load_default()
        font_legend = ImageFont.load_default()

    draw.text((margin, 12), title, fill=(0, 0, 0), font=font_title)

    for i, year in enumerate(years):
        x = margin + i * tile_w
        y = header_h

        img = Image.open(image_paths[i]).convert("RGB")
        img = img.resize((tile_w - 18, tile_h), Image.NEAREST)

        draw.text((x + (tile_w // 2) - 35, 28), str(year), fill=(0, 0, 0), font=font_year)
        canvas.paste(img, (x, y))

    add_legend(draw, margin, header_h + tile_h + 22, font_legend)

    canvas.save(save_path)


def make_combined_panel(years, overlay_paths, color_paths, save_path):
    tile_w, tile_h = 480, 360
    left_w = 110
    header_h = 60
    legend_h = 70
    margin = 25

    canvas_w = left_w + len(years) * tile_w + margin * 2
    canvas_h = header_h + 2 * tile_h + legend_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), "white")
    draw = ImageDraw.Draw(canvas)

    try:
        font_year = ImageFont.truetype("DejaVuSans-Bold.ttf", 26)
        font_label = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
        font_legend = ImageFont.truetype("DejaVuSans.ttf", 18)
    except:
        font_year = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_legend = ImageFont.load_default()

    for i, year in enumerate(years):
        x = margin + left_w + i * tile_w
        draw.text((x + tile_w // 2 - 35, 18), str(year), fill=(0, 0, 0), font=font_year)

    draw.text((margin, header_h + tile_h // 2 - 20), "Overlay", fill=(0, 0, 0), font=font_label)
    draw.text((margin, header_h + tile_h + tile_h // 2 - 20), "Prediction", fill=(0, 0, 0), font=font_label)

    for i in range(len(years)):
        x = margin + left_w + i * tile_w

        overlay = Image.open(overlay_paths[i]).convert("RGB")
        overlay = overlay.resize((tile_w - 18, tile_h), Image.BILINEAR)
        canvas.paste(overlay, (x, header_h))

        color = Image.open(color_paths[i]).convert("RGB")
        color = color.resize((tile_w - 18, tile_h), Image.NEAREST)
        canvas.paste(color, (x, header_h + tile_h))

    add_legend(draw, margin + left_w, header_h + 2 * tile_h + 22, font_legend)

    canvas.save(save_path)


def main():
    ensure_dir(OUT_DIR)

    boundary = gpd.read_file(BOUNDARY_PATH)

    overlay_paths = []
    color_paths = []
    original_paths = []

    for year in YEARS:
        print(f"\n===== 处理 {year} =====")

        image_path = find_year_image(year)
        pred_path = os.path.join(PRED_DIR, f"{year}_pred.tif")

        if not os.path.exists(pred_path):
            raise FileNotFoundError(f"找不到预测结果: {pred_path}")

        year_dir = os.path.join(OUT_DIR, str(year))
        ensure_dir(year_dir)

        geoms_img = get_geoms_for_raster(boundary, image_path)
        geoms_pred = get_geoms_for_raster(boundary, pred_path)

        # 原始影像裁剪预览
        rgb_raw, inside_img = read_clipped_preview(
            image_path,
            geoms_img,
            indexes=list(RGB_BANDS),
            resampling=Resampling.bilinear,
            max_size=MAX_SIZE
        )
        rgb = stretch_rgb(rgb_raw, inside_img)

        # 预测结果裁剪预览
        pred, inside_pred = read_clipped_preview(
            pred_path,
            geoms_pred,
            indexes=1,
            resampling=Resampling.nearest,
            max_size=MAX_SIZE
        )
        pred = pred.astype(np.uint8)

        # 如果原图和预测尺寸有轻微差异，统一到预测尺寸
        if rgb.shape[:2] != pred.shape:
            rgb = resize_to_same(rgb, pred.shape)
            inside_img = resize_to_same(inside_img.astype(np.uint8), pred.shape).astype(bool)

        inside = inside_pred

        # 生成三种单年图
        original = rgb.copy()
        original[~inside] = COLOR_OUTSIDE

        color_only = render_color_only(pred, inside)
        overlay = render_overlay(rgb, pred, inside)

        original_path = os.path.join(year_dir, f"{year}_original_clipped.png")
        color_path = os.path.join(year_dir, f"{year}_prediction_no_basemap.png")
        overlay_path = os.path.join(year_dir, f"{year}_prediction_overlay_clipped.png")

        Image.fromarray(original).save(original_path)
        Image.fromarray(color_only).save(color_path)
        Image.fromarray(overlay).save(overlay_path)

        original_paths.append(original_path)
        color_paths.append(color_path)
        overlay_paths.append(overlay_path)

        print("保存：", original_path)
        print("保存：", color_path)
        print("保存：", overlay_path)

    # 生成横向论文图
    panel_dir = os.path.join(OUT_DIR, "panels")
    ensure_dir(panel_dir)

    make_horizontal_panel(
        YEARS,
        color_paths,
        os.path.join(panel_dir, "cross_year_no_basemap_clipped.png"),
        "Cross-year prediction results without basemap"
    )

    make_horizontal_panel(
        YEARS,
        overlay_paths,
        os.path.join(panel_dir, "cross_year_overlay_clipped.png"),
        "Cross-year prediction results with basemap"
    )

    make_combined_panel(
        YEARS,
        overlay_paths,
        color_paths,
        os.path.join(panel_dir, "cross_year_combined_clipped.png")
    )

    print("\n全部完成！")
    print("单年图输出目录：", OUT_DIR)
    print("论文拼图输出目录：", panel_dir)
    print("建议优先使用：")
    print("  ", os.path.join(panel_dir, "cross_year_no_basemap_clipped.png"))
    print("  ", os.path.join(panel_dir, "cross_year_overlay_clipped.png"))
    print("  ", os.path.join(panel_dir, "cross_year_combined_clipped.png"))


if __name__ == "__main__":
    main()
