"""
YOLO 形式データセットのデータ拡張（鮮明化）。

データセットルート（train/valid/test の各 images/labels 構成）を入力に、
transform_images.py の低レベル API を用いて augmentation を適用する。
出力も同じ split 構造で複製し、dataset.yaml をコピーする。

各ラベル行はトークン数で形式を自動判別する:
  - 5 値 (class cx cy w h)                 → BBOX のみ
  - 56 値 (class cx cy w h + 17 点 x,y,vis) → BBOX + 骨格点(17 点 visibility 込み)
いずれにも当てはまらない行（判別不可行）を 1 つでも含むラベルファイルは、
変な学習データの混入を避けるため、その画像 + ラベルごと出力から除外する。

座標は YOLO 正規化(0-1)。Albumentations はピクセル座標を扱うため、
読み込み直後にピクセル化し、書き戻し直前に正規化へ戻す。
"""

import argparse
import copy
import random
import shutil
from pathlib import Path
from itertools import product

import cv2
import numpy as np
# import ipdb # 

import transform_images as T

# 変換定義
# paramsの値に配列を渡すと、それぞれの値で変換を実行
# ratioを含む項目は、含まない項目の直積で変換したのちratioの割合で変換を適用する
# defaultを含む項目は、単一変換でdefaultと一致する値はスキップされる
TRANSFORMS = [
    {
        "name": "grayscale",
        "params": {},
        "ratio": 0.05,  # 組み合わせ変換の5%に適用
    },
    {
        "name": "clahe",
        "params": {"clip_limit": {"values": [4.0, 8.0]}},
        "ratio": 0.2,  # 組み合わせ変換の20%に適用
    },
    {
        "name": "rotate",
        "params": {
            "angle": {"values": [0, 45, 90, 135, 180, 225, 270, 315], "default": 0}
        },
    },
    {
        "name": "scale",
        "params": {"scale": {"values": [0.6, 0.8, 1.0, 1.2, 1.4, 1.6], "default": 1.0}},
    },
    {
        "name": "brightness_contrast",
        "params": {"brightness": {"values": [-0.2, 0, 0.2], "default": 0}},
    },
    {
        "name": "gamma",
        "params": {"gamma_value": {"values": [60, 80, 100, 120, 140], "default": 100}},
    },
]

# 対応する画像拡張子
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# 骨格点の数（COCO 17 点互換）
NUM_KEYPOINTS = 17

# 処理対象の split サブディレクトリ
SPLITS = ["train", "valid", "test", "val"]
# SPLITS = ["test"]   # 


# =====================================================================
# YOLO ラベル パース / 判別 / 整形 層
# =====================================================================
def classify_label_values(n_tokens: int, label_type: int) -> tuple[str, int] | None:
    """
    ラベル 1 行のトークン数（class_id を含む総数）から形式を判別する。
    戻り値: (kind, kpt_dim) もしくは None（判別不可）
      - ("bbox", 0): class + cx,cy,w,h = 5 値
      - ("pose", 3): class + cx,cy,w,h + 17*(x,y,visibility) = 56 値
      - ("seg", 5): class + (cx,cy)*3 7以上
      - ("obb", 7): class + (cx,cy)*4 9== 
    """

    if label_type == -1:
        if n_tokens == 5:
            return ("bbox", 0)
        if n_tokens == 4 + NUM_KEYPOINTS * 3 + 1:  # 5 + 51 = 56
            return ("pose", 3)
        if n_tokens == 1 + 4 * 2:    # kind + 4点*2
            return ("obb", 7)
        if n_tokens >= 1 + 3 * 2:    # kind + 3点*2 以上
            return ("seg", 5)
    else:
        if label_type == 0:
            return ("bbox", 0)
        if label_type == 1:
            return ("pose", 3)
        if label_type == 2:
            return ("seg", 5)
        if label_type == 3:
            return ("obb", 7)
    return None


def parse_yolo_line(line: str, label_type: int) -> dict | None:
    """
    YOLO ラベル 1 行をパースして record を返す。
    判別不可（値数が想定外、または数値変換不可）の場合は None を返す。
    空行は呼び出し側で除外済みである前提。

    record 構造:
      {"class_id": int, "kind": "bbox"|"pose",
       "bbox": [cx, cy, w, h],     # 正規化のまま保持
       "kpt_flat": [...] | []}     # pose 時のみ（正規化のまま、17*3）
       "seg_flat": []}             # segment 時のみ（正規化のまま、 2*3以上）
    """
    tokens = line.strip().split()
    classified = classify_label_values(len(tokens), label_type)
    if classified is None:
        return None

    kind, _kpt_dim = classified
    try:
        class_id = int(float(tokens[0]))
        values = [float(v) for v in tokens[1:]]
    except ValueError:
        return None

    if kind != "seg" and kind != "obb":
        record = {
            "class_id": class_id,
            "kind": kind,
            "bbox": values[:4],
            "kpt_flat": values[4:] if kind == "pose" else [],
        }
    else:
        bbox_x1 = min([n for i, n in enumerate(values) if i % 2 == 0])
        bbox_x2 = max([n for i, n in enumerate(values) if i % 2 == 0])
        bbox_y1 = min([n for i, n in enumerate(values) if i % 2 != 0])
        bbox_y2 = max([n for i, n in enumerate(values) if i % 2 != 0])
        bbox_cx = (bbox_x1 + bbox_x2) / 2 
        bbox_cy = (bbox_y1 + bbox_y2) / 2 
        bbox_w = abs(bbox_x2-bbox_x1)
        bbox_h = abs(bbox_y2-bbox_y1)
        record = {
            "class_id": class_id,
            "kind": kind,
            "bbox": [bbox_cx, bbox_cy, bbox_w, bbox_h],
            "seg_flat": values if kind == "seg" or kind == "obb" else [],
        }
    return record


def load_yolo_label(txt_path: Path, label_type:int) -> tuple[list[dict], bool]:
    """
    YOLO ラベルファイルを読み込み、(records, ok) を返す。
    判別不可行が 1 つでも含まれる場合は ok=False（呼び出し側でファイルごと除外する）。
    空行は無視する。
    """
    records = []
    ok = True
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = parse_yolo_line(line, label_type)
            if record is None:
                ok = False
                continue
            records.append(record)
    return records, ok


def _fmt_coord(v: float) -> str:
    """正規化座標を 6 桁の小数で整形する。"""
    return f"{v:.6f}"


def _fmt_vis(v: float) -> str:
    """visibility を整数文字列に整形する（0/1/2）。"""
    return str(int(round(v)))


def format_yolo_line(record: dict) -> str:
    """record を YOLO ラベル 1 行の文字列に整形する。"""
    parts = [str(record["class_id"])]
    parts.extend(_fmt_coord(v) for v in record["bbox"])
    if record["kind"] == "pose":
        kpt_flat = record["kpt_flat"]
        for i in range(NUM_KEYPOINTS):
            x, y, v = kpt_flat[i * 3 : i * 3 + 3]
            parts.extend([_fmt_coord(x), _fmt_coord(y), _fmt_vis(v)])
    elif record["kind"] == "seg" or record["kind"] == "obb":
        parts = [str(record["class_id"])]
        seg_flat = record["seg_flat"]
        for i in range(0, len(seg_flat), 2):
            x = seg_flat[i]
            y = seg_flat[i+1]
            parts.extend([_fmt_coord(x), _fmt_coord(y)])
    return " ".join(parts)


# =====================================================================
# 正規化 ⇔ ピクセル 変換層
# =====================================================================
def yolo_bbox_to_pixel(
    cx: float, cy: float, w: float, h: float, iw: int, ih: int
) -> list[float]:
    """正規化 YOLO bbox を pascal_voc ピクセル [x_min, y_min, x_max, y_max] に変換する。"""
    x_min = (cx - w / 2.0) * iw
    y_min = (cy - h / 2.0) * ih
    x_max = (cx + w / 2.0) * iw
    y_max = (cy + h / 2.0) * ih
    if x_min < 0:
       x_min = 0
    if y_min < 0:
       y_min = 0
    if x_max >= iw:
       x_max = iw - 1
    if y_max >= ih:
       y_max = ih - 1
    return [x_min, y_min, x_max, y_max]


def pixel_bbox_to_yolo(
    x_min: float, y_min: float, x_max: float, y_max: float, iw: int, ih: int
) -> list[float]:
    """pascal_voc ピクセル bbox を正規化 YOLO [cx, cy, w, h] に変換する（0-1 にクランプ）。"""
    cx = (x_min + x_max) / 2.0 / iw
    cy = (y_min + y_max) / 2.0 / ih
    w = (x_max - x_min) / iw
    h = (y_max - y_min) / ih
    clamp = lambda v: min(1.0, max(0.0, v))
    return [clamp(cx), clamp(cy), clamp(w), clamp(h)]


def yolo_kpts_to_pixel(
    flat: list[float], iw: int, ih: int
) -> tuple[list[tuple[float, float]], list[float]]:
    """
    正規化骨格点(17*3=51 要素)をピクセル座標の (x, y) リストと visibility リストに分解する。
    戻り値: ([(x, y), ...], [v, ...])（いずれも長さ 17）
    """
    kpts = []
    vis = []
    for i in range(NUM_KEYPOINTS):
        nx, ny, v = flat[i * 3 : i * 3 + 3]
        kpts.append((nx * iw, ny * ih))
        vis.append(v)
    return kpts, vis

def yolo_segs_to_pixel(
    flat: list[float], iw: int, ih: int
) -> tuple[list[tuple[float, float]], list[float]]:
    """
    """
    segs = []
    for i in range(0, len(flat), 2):
        nx, ny = flat[i: i+2]
        segs.append((nx * iw, ny * ih))
    return segs

def pixel_kpts_to_yolo(
    pix_kpts: list[tuple[float, float]],
    vis_list: list[float],
    iw: int,
    ih: int,
    orig_flat: list[float],
) -> list[float]:
    """
    ピクセル骨格点を正規化骨格点(51 要素)へ戻す。
    - 元が未検出（visibility=0、または元座標が (0,0)）の点は (0,0,0) を維持する
    - 変換後に画像範囲外へ出た点は (0,0,0) にクリアする
    - それ以外は正規化し visibility は元の値を維持する
    """
    new_flat = []
    clamp = lambda v: min(1.0, max(0.0, v))
    for i in range(NUM_KEYPOINTS):
        x, y = pix_kpts[i]
        v = vis_list[i]
        orig_x, orig_y, orig_v = orig_flat[i * 3 : i * 3 + 3]

        # 元が未検出の点はそのまま (0,0,0)
        if int(round(orig_v)) == 0 or (orig_x == 0 and orig_y == 0):
            new_flat.extend([0, 0, 0])
            continue
        # 画像範囲外に出た点は NOT LABELED にする
        if x < 0 or x >= iw or y < 0 or y >= ih:
            new_flat.extend([0, 0, 0])
            continue
        new_flat.extend([clamp(x / iw), clamp(y / ih), v])
    return new_flat


def pixel_segs_to_yolo(
    pix_segs: list[tuple[float, float]],
    iw: int,
    ih: int,
    orig_flat: list[float],
) -> list[float]:
    """
    ピクセル点へ戻す。
    - 変換後に画像範囲外へ出た点は (0,0) にクリアする
    """
    new_flat = []
    clamp = lambda v: min(1.0, max(0.0, v))
    for i in range(len(pix_segs)):
        x, y = pix_segs[i]

        if x < 0:
            x = 0
        if x >= iw:
            x = iw - 1
        if y < 0:
            y = 0
        if y >= ih:
            y = ih - 1
        new_flat.extend([clamp(x / iw), clamp(y / ih)])
    return new_flat
# =====================================================================
# record 変換層（image_albumentations の annotation 層に対応）
# =====================================================================
def _is_degenerate_bbox(bbox_px: list[float]) -> bool:
    """ピクセル bbox の幅・高さが 0 以下かどうか。"""
    return len(bbox_px) != 4 or bbox_px[2] <= bbox_px[0] or bbox_px[3] <= bbox_px[1]


def update_record(
    record: dict,
    new_bbox_px: list[float],
    new_kps_px: list[tuple[float, float]] | None,
    vis_list: list[float] | None,
    new_segs_px: list[tuple[float, float]] | None,
    iw: int,
    ih: int,
) -> None:
    """変換後のピクセル bbox / keypoints を record に正規化して書き戻す。"""
    record["bbox"] = pixel_bbox_to_yolo(*new_bbox_px, iw, ih)
    if record["kind"] == "pose" and new_kps_px is not None and vis_list is not None:
        record["kpt_flat"] = pixel_kpts_to_yolo(
            new_kps_px, vis_list, iw, ih, record["kpt_flat"]
        )
    if (record["kind"] == "seg" or record["kind"] == "obb") and new_segs_px is not None :
        record["seg_flat"] = pixel_segs_to_yolo(
            new_segs_px, iw, ih, record["seg_flat"]
        )

def get_crop_region_for_scale_up(
    records: list[dict],
    scale_value: float,
    iw: int,
    ih: int,
) -> tuple[int, int, int, int] | None:
    """
    scale > 1.0 用に、全 record の bbox/keypoints を集約して 1 つのクロップ領域を計算する。
    有効な bbox が 1 つもない場合は None を返す。
    """
    all_bboxes = []
    all_keypoints = []
    all_segments = []
    for record in records:
        bbox_px = yolo_bbox_to_pixel(*record["bbox"], iw, ih)
        if _is_degenerate_bbox(bbox_px):
            continue
        all_bboxes.append(bbox_px)
        if record["kind"] == "pose":
            kpts_px, _ = yolo_kpts_to_pixel(record["kpt_flat"], iw, ih)
            all_keypoints.append(kpts_px)
        elif record["kind"] == "segs" or record["kind"] == "obb":
            segs_px = yolo_segs_to_pixel(record["seg_flat"], iw, ih)
            all_segments.append(segs_px)
        else:
            all_keypoints.append([])

    if not all_bboxes:
        return None

    return T.calculate_crop_region(iw, ih, scale_value, all_bboxes, all_keypoints, all_segments)


def transform_image_with_records(
    image: np.ndarray,
    name: str,
    params: dict = None,
    records: list[dict] = None,
) -> tuple[np.ndarray, list[dict]]:
    """
    画像と record リスト（複数 person）を一括で変換する。

    戻り値: (transformed_image, new_records)
      変換で bbox が画像外に出てドロップされた record は new_records から除外する。
    """
    if params is None:
        params = {}
    if records is None:
        records = []

    h, w = image.shape[:2]

    # record が無い（空ラベル）場合は画像のみ変換
    if not records:
        transformed_image, _, _, _ = T.transform_image_with_targets(image, name, params, "")
        return transformed_image, []

    work_records = copy.deepcopy(records)

    # scale > 1.0 の特別処理: 全 record の bbox/keypoints を集約した
    # 単一のクロップ領域で全 person を一括変換する
    if name == "scale" and params.get("scale", 1.0) > 1.0:
        crop_region = get_crop_region_for_scale_up(work_records, params["scale"], w, h)
        if crop_region is None:
            # 有効な bbox が無い場合は変換せず元のまま返す
            return image.copy(), copy.deepcopy(records)

        transformed_image = None
        kept_records = []
        for record in work_records:
            bbox_px = yolo_bbox_to_pixel(*record["bbox"], w, h)
            if _is_degenerate_bbox(bbox_px):
                continue
            kps_px, vis = (
                yolo_kpts_to_pixel(record["kpt_flat"], w, h)
                if record["kind"] == "pose"
                else (None, None)
            )
            segs_px = (
                yolo_segs_to_pixel(record["seg_flat"], w, h)
                if record["kind"] == "seg" or record["kind"] == "obb"
                else None
            )
            img, new_kps, new_bbox, new_segs = T.apply_scale_crop_transform(
                image, w, h, crop_region, params, record["kind"], keypoints=kps_px, segments=segs_px, bbox=bbox_px
            )
            if True:
                if record["kind"] == "seg":
                    if len(new_segs) < 3:
                        new_segs = []
                elif record["kind"] == "obb":
                    if len(new_segs) < 4:
                        new_segs = []

            if transformed_image is None:
                transformed_image = img
            if not new_bbox:
                # bbox がクロップ領域外でドロップ → 出力から除外
                continue
            if record["kind"] == "seg" or record["kind"] == "obb":
                if len(new_segs) == 0:
                    continue
            update_record(record, new_bbox, new_kps, vis, new_segs, img.shape[1], img.shape[0])
            kept_records.append(record)

        if transformed_image is None:
            transformed_image = image.copy()
        return transformed_image, kept_records

    # 通常の変換: 各 record ごとに低レベル API を呼ぶ
    transformed_image = None
    kept_records = []
    for record in work_records:
        bbox_px = yolo_bbox_to_pixel(*record["bbox"], w, h)
        if _is_degenerate_bbox(bbox_px):
            print("WARNING: bboxの幅または高さが0以下です。スキップします。")
            continue
        kps_px, vis = (
            yolo_kpts_to_pixel(record["kpt_flat"], w, h)
            if record["kind"] == "pose"
            else (None, None)
        )
        segs_px = (
            yolo_segs_to_pixel(record["seg_flat"], w, h)
            if record["kind"] == "seg" or record["kind"] == "obb"
            else None
        )
        img, new_kps, new_bbox, new_segs = T.transform_image_with_targets(
            image, name, params, record["kind"], keypoints=kps_px, segments=segs_px, bbox=bbox_px
        )
        if True:
            if record["kind"] == "seg":
                if len(new_segs) < 3:
                    new_segs = []
            elif record["kind"] == "obb":
                if len(new_segs) < 4:
                    new_segs = []

        if transformed_image is None:
            transformed_image = img
        if not new_bbox:
            # bbox が変換で画像外に出てドロップ → 出力から除外
            continue
        if record["kind"] == "seg" or record["kind"] == "obb":
            if len(new_segs) == 0:
                continue

        update_record(record, new_bbox, new_kps, vis, new_segs, img.shape[1], img.shape[0])
        kept_records.append(record)

    if transformed_image is None:
        # 有効な record がなかった場合は画像のみ変換
        transformed_image, _, _, _ = T.transform_image_with_targets(image, name, params, "")

    return transformed_image, kept_records


# =====================================================================
# 変換の展開 / 組み合わせ層（image_albumentations から流用）
# =====================================================================
def expand_params(params: dict) -> list[tuple[dict, str, bool]]:
    """
    paramsを個別のパラメータに展開する。
    (params_dict, suffix_string, is_default) のタプルのリストを返す。
    is_default=Trueの場合、実質的な無変換（デフォルト値）を示す。
    """
    if not params:
        return [({}, "", False)]

    # {"values": [...], "default": ...} 形式のキーを検索
    keys_with_values = [
        k for k, v in params.items() if isinstance(v, dict) and "values" in v
    ]

    if not keys_with_values:
        # 配列値がない場合、そのまま返す（サフィックスはパラメータ値から生成）
        suffix = "_".join(str(v) for v in params.values())
        return [(params, f"_{suffix}" if suffix else "", False)]

    # 現時点では単一の配列キーのみ対応
    if len(keys_with_values) > 1:
        raise ValueError("複数の配列パラメータは未対応です")

    key = keys_with_values[0]
    param_def = params[key]
    values = param_def["values"]
    default_val = param_def.get("default")  # defaultが無いケースはNone
    other_params = {k: v for k, v in params.items() if k != key}

    result = []
    for val in values:
        expanded = {**other_params, key: val}
        suffix = f"_{val}"
        # defaultが指定されていて値と一致する場合のみ is_default=True
        is_default = default_val is not None and val == default_val
        result.append((expanded, suffix, is_default))
    return result


def expand_transform(transform_def: dict) -> list[tuple[str, dict, str, bool]]:
    """
    1つの変換定義を展開する。
    (name, params_dict, suffix_string, is_default) のタプルのリストを返す。
    """
    name = transform_def["name"]
    params = transform_def["params"]
    result = []
    for expanded_params, param_suffix, is_default in expand_params(params):
        result.append((name, expanded_params, param_suffix, is_default))
    return result


def get_all_expanded_transforms() -> list[tuple[str, dict, str, bool]]:
    """全ての変換定義を展開したリストを取得"""
    all_transforms = []
    for transform_def in TRANSFORMS:
        all_transforms.extend(expand_transform(transform_def))
    return all_transforms


def get_combined_transforms() -> list[list[tuple[str, dict, str, bool]]]:
    """
    全ての変換の組み合わせを生成する。
    ratioフィールドを持つ変換は直積から除外される。
    各組み合わせは [(name, params, suffix, is_default), ...] のリスト。
    """
    # ratioなしの変換定義のみ直積に参加
    expanded_per_transform = []
    for transform_def in TRANSFORMS:
        if "ratio" not in transform_def:
            expanded_per_transform.append(expand_transform(transform_def))

    # 全ての組み合わせを直積で生成
    combinations = list(product(*expanded_per_transform))
    return [list(combo) for combo in combinations]


# =====================================================================
# 入出力 / 走査層
# =====================================================================
def save_transformed_outputs(
    image: np.ndarray,
    records: list[dict],
    output_stem: str,
    suffix: str,
    out_images: Path,
    out_labels: Path,
) -> None:
    """変換後の画像と YOLO ラベルを images/labels に保存する。"""
    output_image_path = out_images / f"{output_stem}{suffix}"
    cv2.imwrite(str(output_image_path), image)

    output_label_path = out_labels / f"{output_stem}.txt"
    lines = [format_yolo_line(record) for record in records]
    with open(output_label_path, "w", encoding="utf-8") as f:
        if lines:
            f.write("\n".join(lines) + "\n")
    print(f"保存: {output_image_path}")


def build_transform_tasks(
    multiple: bool,
) -> list[tuple[list[tuple[str, dict, str]], bool]]:
    """
    適用する変換タスクのプールを構築する。
    各タスクは (steps, is_combo):
      steps   : [(name, params, param_suffix), ...] の変換ステップ列
      is_combo: 複合変換タスクか（ratio変換の確率付与の対象かどうか）

    multiple=False: 単一変換タスクのみ
    multiple=True : 単一変換タスク + 複合変換タスク
    （image_albumentations.py と異なり、max_combinations は単一・複合を
      合わせたプール全体に対する出力件数の上限として apply_transform_tasks で扱う）
    """
    tasks: list[tuple[list[tuple[str, dict, str]], bool]] = []

    # 単一変換（デフォルト値=実質無変換は除外）
    for name, params, param_suffix, is_default in get_all_expanded_transforms():
        if is_default:
            continue
        tasks.append(([(name, params, param_suffix)], False))

    # 複合変換
    if multiple:
        for combo in get_combined_transforms():
            if all(is_default for _, _, _, is_default in combo):
                # 全てデフォルトの変換（実質的な無変換）は除外
                continue
            steps = [
                (name, params, param_suffix)
                for name, params, param_suffix, _ in combo
            ]
            tasks.append((steps, True))

    return tasks


def apply_transform_tasks(
    image: np.ndarray,
    records: list[dict],
    stem: str,
    suffix: str,
    out_images: Path,
    out_labels: Path,
    multiple: bool,
    max_combinations: int = 0,
) -> None:
    """
    変換タスクのプールから max_combinations 件を選んで適用・保存する。

    max_combinations=0 は全件。単一変換のみ（multiple=False）の場合は単一変換
    プールから、複合変換あり（multiple=True）の場合は単一+複合の統合プールから
    件数を選ぶ。
    """
    tasks = build_transform_tasks(multiple)
    if max_combinations > 0 and len(tasks) > max_combinations:
        tasks = random.sample(tasks, max_combinations)

    # ratioフィールドを持つ変換定義（複合変換タスクにのみ確率的に追加）
    ratio_transforms = [t for t in TRANSFORMS if "ratio" in t]

    for steps, is_combo in tasks:
        actual_steps = list(steps)
        if is_combo:
            for rt in ratio_transforms:
                if random.random() < rt["ratio"]:
                    expanded = expand_transform(rt)
                    name, params, param_suffix, _ = random.choice(expanded)
                    actual_steps.append((name, params, param_suffix))

        transformed = image.copy()
        current_records = records
        name_parts = []
        for name, params, param_suffix in actual_steps:
            transformed, current_records = transform_image_with_records(
                transformed, name, params, current_records
            )
            name_parts.append(f"{name}{param_suffix}")

        output_stem = f"{stem}_{'_'.join(name_parts)}"
        save_transformed_outputs(
            transformed, current_records, output_stem, suffix, out_images, out_labels
        )


def find_image_files(folder_path: Path) -> list[Path]:
    """フォルダ内の全画像ファイルを検索する。"""
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        image_files.extend(folder_path.glob(f"*{ext}"))
        image_files.extend(folder_path.glob(f"*{ext.upper()}"))
    return sorted(set(image_files))


def process_image(
    image_path: Path,
    label_path: Path,
    out_images: Path,
    out_labels: Path,
    multiple: bool,
    max_combinations: int = 0,
    label_type: int = -1,
) -> None:
    """1 枚の画像に対して変換を適用して保存する。"""
    records, ok = load_yolo_label(label_path, label_type)
    if not ok:
        # 判別不可行を含むファイルは、画像・ラベルとも出力しない
        print(
            f"警告: 判別できないラベル行を含むため除外します（出力なし）: {label_path}"
        )
        return

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"警告: 画像を読み込めませんでした: {image_path}")
        return

    stem = image_path.stem
    suffix = image_path.suffix

    apply_transform_tasks(
        image, records, stem, suffix, out_images, out_labels, multiple, max_combinations
    )


def process_split(
    in_images: Path,
    in_labels: Path,
    out_images: Path,
    out_labels: Path,
    multiple: bool,
    max_combinations: int = 0,
    label_type: int = -1,
) -> None:
    """1 つの split（images/labels）配下の全画像を処理する。"""
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    image_files = find_image_files(in_images)
    if not image_files:
        print(f"画像が見つかりません: {in_images}")
        return

    no_label = 0
    for image_path in image_files:
        label_path = in_labels / (image_path.stem + ".txt")
        if not label_path.exists():
            # ラベルが無い画像はスキップ（出力しない）
            no_label += 1
            continue
        process_image(
            image_path, label_path, out_images, out_labels, multiple, max_combinations, label_type
        )

    if no_label:
        print(f"ラベル無しでスキップした画像数: {no_label}（{in_images}）")


def copy_dataset_yaml(in_root: Path, out_root: Path) -> None:
    """ルートの dataset.yaml を出力先へコピーする。"""
    src = in_root / "dataset.yaml"
    if src.exists():
        out_root.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, out_root / "dataset.yaml")
        print(f"dataset.yaml をコピー: {out_root / 'dataset.yaml'}")


def process_dataset(
    in_root: Path, out_root: Path, multiple: bool, max_combinations: int = 0, label_type: int = -1
) -> None:
    """
    データセットルート配下の train/valid/test を走査して処理する。
    各 split の images/labels を出力先へ同じ構造で複製する。
    """
    found_any = False
    for split in SPLITS:
        in_images = in_root / split / "images"
        in_labels = in_root / split / "labels"
        if not in_images.is_dir():
            continue
        found_any = True
        print(f"\n[split] {split}")
        process_split(
            in_images,
            in_labels,
            out_root / split / "images",
            out_root / split / "labels",
            multiple,
            max_combinations,
            label_type,
        )

    if not found_any:
        print(
            f"警告: train/valid/test のいずれも見つかりませんでした: {in_root}"
        )
        return

    copy_dataset_yaml(in_root, out_root)


def main():
    parser = argparse.ArgumentParser(description="YOLO形式データセットのデータ拡張スクリプト")
    parser.add_argument(
        "--input_path", required=True, help="入力データセットルート（train/valid/test を含む）"
    )
    parser.add_argument("--output_path", required=True, help="出力ディレクトリ")
    parser.add_argument(
        "--multiple",
        type=int,
        default=0,
        help="0: 単一変換のみ, 1: 単一変換+組み合わせ変換",
    )
    parser.add_argument(
        "--max_combinations",
        type=int,
        default=0,
        help=(
            "出力する変換バリエーションの最大件数（0で制限なし）。"
            "multiple=0 は単一変換プール、multiple=1 は単一+複合の統合プールから選ぶ"
        ),
    )
    parser.add_argument(
        "--label_type",
        type=int,
        default=-1,
        help=(
            "yoloラベルタイプ"
            " -1, 自動判別, 0:BBOX, 1:pose, 2:segment, 3:obb"
        ),
    )
    args = parser.parse_args()

    input_dir = Path(args.input_path)
    output_dir = Path(args.output_path)
    multiple = args.multiple == 1

    if not input_dir.exists():
        print(f"エラー: 入力ディレクトリが存在しません: {input_dir}")
        return

    print(f"入力: {input_dir}")
    print(f"出力: {output_dir}")
    print(f"変換: {[t['name'] for t in TRANSFORMS]}")
    print(f"組み合わせ: {'有効' if multiple else '無効'}")

    process_dataset(input_dir, output_dir, multiple, args.max_combinations, args.label_type)
    print("\n完了")


if __name__ == "__main__":
    main()
