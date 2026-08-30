"""
YOLO形式のラベル(BBOX/セグメンテーション)を元画像にBBOXとしてプロットする(データセット検証用)

input_path内の images/ と labels/ を決め打ちで参照し、
各ラベル行を以下の方針で描画する:
  - BBOX形式(5値: class cx cy w h)         → そのまま矩形を描画
  - セグメンテーション形式(class + 2n個の座標) → 多角形の外接矩形を算出してBBOXとして描画

多角形の輪郭線や塗りつぶしは行わず、矩形のみを出力する。
"""

import argparse
from pathlib import Path

import numpy as np
import cv2

import ipdb


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# 描画色
BBOX_COLOR = (255, 0, 0)  # 青
TEXT_COLOR = (0, 255, 255)  # 黄
BBOX_THICKNESS = 2

NUM_KEYPOINTS = 17

def parse_label_line(line):
    """
    YOLOラベル1行をパースする。
    戻り値: (class_id, kind, values) もしくは None(不正行)
      - kind="bbox": values = [cx, cy, w, h]  (長さ4)
      - kind="seg" : values = [x1, y1, x2, y2, ...] (長さ2n, n>=3)
    """
    tokens = line.strip().split()
    if len(tokens) < 5:
        return None, None, None

    try:
        class_id = int(float(tokens[0]))
        values = [float(v) for v in tokens[1:]]
    except ValueError:
        return None, None, None

    # BBOX形式
    if len(values) == 4:
        return class_id, "bbox", values

    # keypoint
    if len(values) == 4 + NUM_KEYPOINTS * 3:
        return class_id, "pose", values

    # OBB ４点
    if len(values) == 4*2:
        return class_id, "obb", values

    # セグメンテーション形式(偶数個かつ6点以上: 3頂点以上)
    #   obb もセグメンテーション扱いにする
    if len(values) >= 6 and len(values) % 2 == 0:
        return class_id, "seg", values

    return None, None, None


class_name = ["player", "goalkeeper", "referee", "spectator"]

def draw_bbox_pixel(image, class_id, x1, y1, x2, y2):
    """ピクセル座標の矩形とクラスラベルを描画"""
    cv2.rectangle(image, (x1, y1), (x2, y2), BBOX_COLOR, BBOX_THICKNESS)

    label = f"cls:{class_id}"
    label = class_name[class_id]
    cv2.putText(
        image,
        label,
        (x1, max(y1 - 5, 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        TEXT_COLOR,
        1,
        cv2.LINE_AA,
    )


def draw_from_bbox(image, class_id, cx, cy, w, h):
    """正規化BBOXをピクセル矩形に変換して描画"""
    ih, iw = image.shape[:2]
    x1 = int(round((cx - w / 2.0) * iw))
    y1 = int(round((cy - h / 2.0) * ih))
    x2 = int(round((cx + w / 2.0) * iw))
    y2 = int(round((cy + h / 2.0) * ih))

    draw_bbox_pixel(image, class_id, x1, y1, x2, y2)

def draw_from_keypoints(image, class_id, values ):
    cx, cy, w, h = values[:4]
    draw_from_bbox(image, class_id, cx, cy, w, h)

    # フォント設定
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    font_thickness = 1

    # マーカーの色 (緑)
    color = (0, 255, 0)

    hh, ww = image.shape[:2]
    idx = 0
    for i in range(0, len(values[4:]), 3):
        px = round(values[4+i] * ww)
        py = round(values[4+i+1] * hh)
        if px != 0 or py != 0:
            label = f"*{idx}"
            cv2.putText(image, label, (px, py), font, font_scale, color, font_thickness, cv2.LINE_AA)
        idx += 1
    return image

def draw_from_segmentation(image, class_id, coords):
    """セグメンテーション多角形の外接矩形を算出してBBOXとして描画"""
    ih, iw = image.shape[:2]

    coords = np.array(coords, dtype=np.float32)
    coords[0::2] *= iw
    coords[1::2] *= ih

    xs = [coords[i] for i in range(0, len(coords), 2)]
    ys = [coords[i] for i in range(1, len(coords), 2)]

    if len(xs) < 3 or len(ys) < 3:
        return

    x1 = int(round(min(xs)))
    y1 = int(round(min(ys)))
    x2 = int(round(max(xs)))
    y2 = int(round(max(ys)))

    pts = coords.reshape((-1, 1, 2)).astype(np.int32)
    cv2.fillPoly(image, [pts], color=255)
    draw_bbox_pixel(image, class_id, x1, y1, x2, y2)

def draw_from_polyline(image, class_id, coords):
    ih, iw = image.shape[:2]
    coords = np.array(coords, dtype=np.float32)
    coords[0::2] *= iw
    coords[1::2] *= ih

    x1 = int(coords[0])
    y1 = int(coords[1])
    x2 = x1
    y2 = y1

    pts = coords.reshape((-1, 1, 2)).astype(np.int32)
    # cv2.fillPoly(image, [pts], color=255)
    cv2.polylines(image, [pts], isClosed=True, color=(255, 0, 0), thickness=2)
    draw_bbox_pixel(image, class_id, x1, y1, x2, y2)

def find_image_files(folder_path: Path):
    """フォルダ内の全画像ファイルを検索"""
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(folder_path.glob(f"*{ext}"))
        image_files.extend(folder_path.glob(f"*{ext.upper()}"))

    return sorted(set(image_files))


def process_dataset(input_dir: Path, output_dir: Path):
    """input_dir/images の全画像に input_dir/labels のラベルを重ねて output_dir に保存"""
    images_dir = input_dir / "images"
    labels_dir = input_dir / "labels"

    if not images_dir.is_dir():
        print(f"Error: images directory not found: {images_dir}")
        return
    if not labels_dir.is_dir():
        print(f"Error: labels directory not found: {labels_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = find_image_files(images_dir)
    if not image_files:
        print(f"No image files found in: {images_dir}")
        return

    processed = 0
    no_label = 0
    empty_label = 0

    for image_path in image_files:
        # print( image_path) # 
        label_path = labels_dir / (image_path.stem + ".txt")

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Warning: could not read image: {image_path.name}")
            continue

        if not label_path.exists():
            no_label += 1
            # ラベルが無い画像もそのまま出力(検証時に判別できるよう)
            cv2.imwrite(str(output_dir / image_path.name), image)
            continue

        with open(label_path, "r", encoding="utf-8") as f:
            lines = [ln for ln in f.readlines() if ln.strip()]


        if not lines:
            empty_label += 1
            print( "Empty label file : ", image_path.name) 
            cv2.imwrite(str(output_dir / image_path.name), image)
            continue

        for line in lines:
            parsed = parse_label_line(line)
            if parsed is None:
                print(f"Warning: invalid label line in {label_path.name}: {line.strip()}")
                continue

            class_id, kind, values = parsed
            if kind == "bbox":
                cx, cy, w, h = values
                # print( "BBBOX: :", values ) # dbg
                # print( "Error : ", image_path.name ) # DBG
                # ipdb.set_trace() # dbg

                draw_from_bbox(image, class_id, cx, cy, w, h)
            elif kind == "pose":
                draw_from_keypoints(image, class_id, values )
            elif kind == "seg":
                if len(values) < 3:
                    print( "Error : ", image_path.name ) # DBG
                draw_from_segmentation(image, class_id, values)
            elif kind == "obb":
                draw_from_polyline(image, class_id, values)

        cv2.imwrite(str(output_dir / image_path.name), image)
        processed += 1

    print(f"\nTotal images: {len(image_files)}")
    print(f"Processed with labels: {processed}")
    print(f"No label file: {no_label}")
    print(f"Empty label file: {empty_label}")


def main():
    parser = argparse.ArgumentParser(
        description="Plot YOLO labels as BBOX on images "
        "(segmentation polygons are reduced to their bounding rectangle).",
    )
    parser.add_argument(
        "--input_path",
        required=True,
        help="Path to dataset folder containing images/ and labels/ subfolders",
    )
    parser.add_argument(
        "--output_path",
        required=True,
        help="Path to output folder",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_path)
    output_dir = Path(args.output_path)

    if not input_dir.exists():
        print(f"Error: input directory not found: {input_dir}")
        return

    print(f"Input : {input_dir}")
    print(f"Output: {output_dir}")
    print()

    process_dataset(input_dir, output_dir)
    print("\nDone")


if __name__ == "__main__":
    main()
