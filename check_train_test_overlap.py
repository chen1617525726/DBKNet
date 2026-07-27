import os
import rasterio
from shapely.geometry import box
from shapely.strtree import STRtree
import numpy as np

TRAIN_DIR = "./datasets/train/images"
TEST_DIR = "./datasets/test/images"

def get_bounds(path):
    with rasterio.open(path) as src:
        b = src.bounds
        return box(b.left, b.bottom, b.right, b.top)

def load_boxes(folder):
    items = []
    for f in os.listdir(folder):
        if f.lower().endswith((".tif", ".tiff")):
            p = os.path.join(folder, f)
            try:
                geom = get_bounds(p)
                items.append((f, geom))
            except Exception as e:
                print("读取失败:", p, e)
    return items

train_items = load_boxes(TRAIN_DIR)
test_items = load_boxes(TEST_DIR)

train_names = [name for name, geom in train_items]
train_geoms = [geom for name, geom in train_items]

tree = STRtree(train_geoms)

overlap_count = 0
max_ratios = []
heavy_overlap = []

for test_name, test_geom in test_items:
    candidates = tree.query(test_geom)
    max_ratio = 0.0
    max_train_name = None

    for cand in candidates:
        # 兼容 Shapely 2.x：query 返回的是索引
        if isinstance(cand, (int, np.integer)):
            train_geom = train_geoms[int(cand)]
            train_name = train_names[int(cand)]
        else:
            # 兼容 Shapely 1.x：query 返回的是 geometry
            train_geom = cand
            train_name = "unknown"

        inter_area = test_geom.intersection(train_geom).area

        if inter_area > 0:
            ratio = inter_area / test_geom.area
            if ratio > max_ratio:
                max_ratio = ratio
                max_train_name = train_name

    if max_ratio > 0:
        overlap_count += 1

    if max_ratio > 0.2:
        heavy_overlap.append((test_name, max_train_name, max_ratio))

    max_ratios.append(max_ratio)

print("Train patches:", len(train_items))
print("Test patches:", len(test_items))
print("Test patches overlapping with train:", overlap_count)
print("Overlap ratio:", overlap_count / max(1, len(test_items)))
print("Max overlap ratio:", max(max_ratios) if max_ratios else 0)
print("Mean max overlap ratio:", sum(max_ratios) / max(1, len(max_ratios)))

print("\nExamples with overlap ratio > 0.2:")
for item in heavy_overlap[:20]:
    print(item[0], "<->", item[1], "overlap =", round(item[2], 4))
