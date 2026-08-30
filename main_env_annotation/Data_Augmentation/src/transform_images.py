"""
画像および骨格点・BBOXの変換をalbumentationsで行う。

データ形式（COCO JSON / pose_inp CSV 等）に依存せず、画像と
(keypoints, bbox) のみを受け取って Albumentations 変換を適用する。
データ形式に依存する処理は呼び出し側（image_albumentations.py /
transform_lgm_csv.py）に置く。
"""

import numpy as np
import cv2
import albumentations as A


# グレースケール
def grayscale(**params) -> A.BasicTransform:
    return A.ToGray(p=1.0)


# CLAHE
# clip_limit: 1-8, -1 is skip
def clahe(**params) -> A.BasicTransform:
    clip_limit = params.get("clip_limit", 1.0)
    if clip_limit < 0:
        return A.NoOp()
    return A.CLAHE(clip_limit=clip_limit, p=1.0)


# 回転
def rotate(**params) -> A.BasicTransform:
    angle = params.get("angle", 0)
    fit_output = params.get("fit_output", True)
    return A.Affine(rotate=(angle, angle), fit_output=fit_output, p=1.0)


# 縮尺変更
# 拡大はプロットが画像外に外れる可能性があるため、
# クロップを調整したapply_scale_crop_transform関数で行っている
# scale: 1.0が基準。0.8で80%縮小、1.2で120%拡大
def scale(**params) -> A.BasicTransform:
    scale_value = params.get("scale", 1.0)
    return A.Affine(scale=(scale_value, scale_value), p=1.0)


# 明るさ・コントラスト
# brightness, contrast: 0が基準で-1.0~1.0
def brightness_contrast(**params) -> A.BasicTransform:
    brightness = params.get("brightness", 0.0)
    contrast = params.get("contrast", 0.0)
    return A.RandomBrightnessContrast(
        brightness_limit=(brightness, brightness),
        contrast_limit=(contrast, contrast),
        p=1.0,
    )


# ガンマ補正
# gamma: 100が基準。100より大きいと暗部が明るくなり、100より小さいと暗くなる
def gamma(**params) -> A.BasicTransform:
    gamma_value = params.get("gamma_value", 100)
    return A.RandomGamma(gamma_limit=(gamma_value, gamma_value), p=1.0)


# トーンカーブ
# scale: カーブの変動の大きさ。0.0~1.0で指定。大きいほど変化が激しい
def tone_curve(**params) -> A.BasicTransform:
    scale = params.get("scale", 0.1)
    return A.RandomToneCurve(scale=scale, p=1.0)


# 色相・彩度・明度
# hue: 色相シフト量（-180~180）
# saturation: 彩度シフト量（-255~255）
# value: 明度シフト量（-255~255）
def hue_saturation_value(**params) -> A.BasicTransform:
    hue = params.get("hue", 0)
    saturation = params.get("saturation", 0)
    value = params.get("value", 0)
    return A.HueSaturationValue(
        hue_shift_limit=(hue, hue),
        sat_shift_limit=(saturation, saturation),
        val_shift_limit=(value, value),
        p=1.0,
    )


# scale > 1.0 かつ複数BBOXが存在する場合の場合のクロップ領域を計算する
def calculate_crop_region(
    image_w: int,
    image_h: int,
    scale_value: float,
    bboxes: list[list[float]],
    all_keypoints: list[list[tuple[float, float]]] = None,
    all_segments: list[list[tuple[float, float]]] = None,
) -> tuple[int, int, int, int]:
    """
    scale > 1.0 の場合にBBOX中心基準でクロップ領域を計算する。
    画像の端にいる人物が画像外に配置されることを避けるためクロップ領域の調整を行っている。

    引数:
      image_w, image_h: 元の画像サイズ
      scale_value: 拡大率（例: 1.2）
      bboxes: 全アノテーションのBBOX一覧 [[x_min, y_min, x_max, y_max], ...]
      all_keypoints: 全アノテーションのkeypoints一覧 [[(x,y), ...], ...]（省略可）

    戻り値: (crop_x_min, crop_y_min, crop_x_max, crop_y_max)
    """
    crop_w = int(round(image_w / scale_value))
    crop_h = int(round(image_h / scale_value))

    # bboxが空の場合は画像中心ベースでクロップ領域を返す
    if not bboxes:
        cx, cy = image_w // 2, image_h // 2
        x_min = max(0, cx - crop_w // 2)
        y_min = max(0, cy - crop_h // 2)
        x_max = min(image_w, x_min + crop_w)
        y_max = min(image_h, y_min + crop_h)
        return x_min, y_min, x_max, y_max

    if all_keypoints is None:
        all_keypoints = []
    if all_segments is None:
        all_segments = []

    # 全BBOXの重心を計算
    cx_sum, cy_sum = 0.0, 0.0
    for bbox in bboxes:
        cx_sum += (bbox[0] + bbox[2]) / 2
        cy_sum += (bbox[1] + bbox[3]) / 2
    center_x = cx_sum / len(bboxes)
    center_y = cy_sum / len(bboxes)

    # 全BBOXと有効な骨格点の最小/最大座標を求める
    all_x = []
    all_y = []
    for bbox in bboxes:
        all_x.extend([bbox[0], bbox[2]])
        all_y.extend([bbox[1], bbox[3]])
    for keypoints in all_keypoints:
        for kx, ky in keypoints:
            # (0, 0) は未検出としてスキップ
            if kx > 0 and ky > 0:
                all_x.append(kx)
                all_y.append(ky)
    for segments in all_segments:
        for kx, ky in segments:
            all_x.append(kx)
            all_y.append(ky)

    min_x, max_x = min(all_x), max(all_x)
    min_y, max_y = min(all_y), max(all_y)



    # 横方向の重心中心のクロップ領域を算出
    crop_left = center_x - crop_w / 2
    crop_right = crop_left + crop_w
    # 横方向の全骨格点・BBOXの範囲がクロップサイズ未満の場合は、収まるように中心を調整する
    if max_x - min_x <= crop_w:
        # ポイント範囲がクロップ幅に収まる場合、範囲全体が入るように調整
        if min_x < crop_left:
            crop_left = min_x
            crop_right = crop_left + crop_w
        if max_x > crop_right:
            crop_right = max_x
            crop_left = crop_right - crop_w

    # 縦方向の重心中心のクロップ領域を算出
    crop_top = center_y - crop_h / 2
    crop_bottom = crop_top + crop_h
    # 縦方向の全骨格点・BBOXの範囲がクロップサイズ未満の場合は、収まるように中心を調整する
    if max_y - min_y <= crop_h:
        if min_y < crop_top:
            crop_top = min_y
            crop_bottom = crop_top + crop_h
        if max_y > crop_bottom:
            crop_bottom = max_y
            crop_top = crop_bottom - crop_h

    # クロップ領域が画像範囲外にはみ出す場合は画像範囲内に調整する
    if crop_left < 0:
        crop_right -= crop_left
        crop_left = 0
    if crop_top < 0:
        crop_bottom -= crop_top
        crop_top = 0
    if crop_right > image_w:
        crop_left -= crop_right - image_w
        crop_right = image_w
    if crop_bottom > image_h:
        crop_top -= crop_bottom - image_h
        crop_bottom = image_h

    # 最終クランプ（丸め誤差の保険のためキャスト後にmin, maxを取っている）
    crop_x_min = max(0, int(round(crop_left)))
    crop_y_min = max(0, int(round(crop_top)))
    crop_x_max = min(image_w, int(round(crop_right)))
    crop_y_max = min(image_h, int(round(crop_bottom)))

    return crop_x_min, crop_y_min, crop_x_max, crop_y_max


# scale > 1.0 のクロップ+リサイズ変換を適用する
def apply_scale_crop_transform(
    image: np.ndarray,
    image_w: int,
    image_h: int,
    crop_region: tuple[int, int, int, int],
    params: dict = None,
    kind: str = None, 
    keypoints: list[tuple[float, float]] = None,
    segments: list[tuple[float, float]] = None,
    bbox: list[float] = None,
) -> tuple[np.ndarray, list[tuple[float, float]] | None, list[float] | None]:
    """
    scale > 1.0 の変換に関して、BBOX中心基準で計算済みのクロップ領域を
    画像・骨格点・BBOX に適用する。
    apply_transform_with_keypoints_and_bboxを使用するとComposeがネストするため使わない。
    keypoints / bbox が None の場合はそれぞれ None を返す。
    """
    crop_x_min, crop_y_min, crop_x_max, crop_y_max = crop_region

    crop_resize = [
        A.Crop(
            x_min=crop_x_min,
            y_min=crop_y_min,
            x_max=crop_x_max,
            y_max=crop_y_max,
            p=1.0,
        ),
        A.Resize(height=image_h, width=image_w, p=1.0),
    ]

    compose_kwargs = {}
    call_kwargs = {"image": image}
    if keypoints is not None:
        compose_kwargs["keypoint_params"] = A.KeypointParams(
            format="xy", remove_invisible=False
        )
        call_kwargs["keypoints"] = keypoints
    if segments is not None:
        call_kwargs["segments"] = segments

    if bbox is not None:
        compose_kwargs["bbox_params"] = A.BboxParams(
            format="pascal_voc", label_fields=["class_labels"]
        )
        call_kwargs["bboxes"] = [bbox]
        call_kwargs["class_labels"] = [0]

    composed = A.Compose(crop_resize, **compose_kwargs)
    result = composed(**call_kwargs)
    if segments is not None:
        if "scale" in params:
             scale = params["scale"]
             if scale > 1.0:
                 result["segments"] = rotate_scale_segment(image, segments, result['bboxes'], [0], composed, 2, kind)

    new_keypoints = result["keypoints"] if keypoints is not None else None
    new_segments = result["segments"] if segments is not None else None
    new_bbox = None
    if bbox is not None:
        new_bbox = list(result["bboxes"][0]) if result["bboxes"] else []
    return result["image"], new_keypoints, new_bbox, new_segments


def apply_transform(image: np.ndarray, transform: A.BasicTransform) -> np.ndarray:
    """変換を適用して画像を返す"""
    result = transform(image=image)
    return result["image"]


def apply_transform_with_keypoints_and_bbox(
    image: np.ndarray,
    transform: A.BasicTransform,
    keypoints: list[tuple[float, float]],
    bbox: list[float],
) -> tuple[np.ndarray, list[tuple[float, float]], list[float]]:
    """
    画像、keypoints、BBOXに変換を適用する。
    keypoints: (x, y) タプルのリスト
    bbox: [x_min, y_min, x_max, y_max] (pascal_voc format)
    戻り値: (変換後の画像, 変換後のkeypoints, 変換後のbbox)
    """
    composed = A.Compose(
        [transform],
        keypoint_params=A.KeypointParams(format="xy", remove_invisible=False),
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
    )
    # bboxにはclass_labelが必要
    bboxes = [bbox]
    class_labels = [0]

    result = composed(
        # image=image, keypoints=keypoints, bboxes=bboxes, class_labels=class_labels
        image=image, keypoints=keypoints, bboxes=bboxes, class_labels=class_labels
    )

    new_bbox = list(result["bboxes"][0]) if result["bboxes"] else []
    return result["image"], result["keypoints"], new_bbox

def rotate_segment_points(segs, angle, img_width, img_height):
    # 中心
    cx, cy = img_width / 2.0, img_height / 2.0
    # 回転行列の作成 (OpenCVの getRotationMatrix2D を利用)
    # ※反時計回りを正とするため、角度の符号に注意
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

    # 同次座標系にして回転行列を適用するために、1の列を追加
    np_segs = np.array(segs)
    ones = np.ones((np_segs.shape[0], 1), dtype=np.float32)
    points_homo = np.hstack([np_segs, ones])
    # 回転後のピクセル座標を計算 (N x 2)
    rotated_points = points_homo.dot(M.T)

    # 再び画像サイズで正規化 (0〜1の範囲、かつ境界をクリップ)
    rotated_points[:, 0] = np.clip(rotated_points[:, 0] / img_width, 0.0, 1.0)
    rotated_points[:, 1] = np.clip(rotated_points[:, 1] / img_height, 0.0, 1.0)

    return rotated_points

def polyline_to_obb(polyline):
    """
    ポリライン（点群座標のリスト）から角度付きBBOX（OBB）情報を計算します。
    Args:
        polyline (list or np.ndarray): [[x1, y1], [x2, y2], ...] 形状の座標リスト
    Returns:
        4点のpolyline形状の座標リスト
    """
    # 1. 入力ポリラインを OpenCV が処理できる NumPy 配列（float32またはint32）に変換
    pts = np.array(polyline, dtype=np.float32)

   # 2. 最小外接矩形 (Minimum Area Rectangle) を計算
    # rect の中身: ((中心x, 中心y), (幅, 高さ), 回転角度度数)
    # ※角度は一般的に [-90, 0] または [0, 90] の範囲で返されます
    rect = cv2.minAreaRect(pts)
    (cx, cy), (w, h), angle_deg = rect

    # 3. 4つの頂点座標を取得（浮動小数点数）
    box_corners = cv2.boxPoints(rect)  # 形状: (4, 2) の頂点座標リスト

    # 4. 頂点座標を「常に一定の順序（例：右上から時計回り）」に揃えるための並び替え（オプション）
    # 通常は cv2.boxPoints が時計回りで返しますが、始点を一貫させたい場合に有効です
    # box_corners = np.array(sorted(box_corners, key=lambda x: (x[1], x[0]))) # 簡易ソート

    return box_corners


def rotate_scale_segment(image, segments, bboxes, class_labels, composed, seg_f, kind): 
    # grayimg = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ih, iw = image.shape[:2]
    pts = np.array(segments, np.int32)
    grayimg = np.zeros((ih, iw), dtype=np.uint8)
    # grayimg = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)   # 
    if len(pts) < 3:
        return []
    cv2.fillPoly(grayimg, [pts], color=255)
    result = composed(image=grayimg, class_labels=class_labels) 
    if bboxes is None:
        return []
    if bboxes == []:
        return []

    x1 = int(bboxes[0][0])
    y1 = int(bboxes[0][1])
    x2 = int(bboxes[0][2])
    y2 = int(bboxes[0][3])
    # cv2.rectangle(result["image"], (x1, y1), (x2, y2), (255,255,255), 3)  
    # cv2.imwrite("03.jpg", result["image"]) # 

    cropimg = result["image"][y1:y2,x1:x2]
    # 輪郭を取得
    _, thresh = cv2.threshold(cropimg, 250, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
           
    # 切り取る前の座標に戻す
    new_segments = segments
    new_segs = []
    if len(contours) > 0:
        for cnt in contours:
            for cnt2 in cnt:
                for cnt3 in cnt2:
                   if len(cnt3) != 2:
                       continue
                   cnt3[0] += x1
                   cnt3[1] += y1
                   new_segs.append([cnt3[0], cnt3[1]])

        # pts = np.array(contours, np.int32)
        # tmpimg = result["image"] # 
        # pts = np.array(new_segs, dtype=np.int32)
        # cv2.fillPoly(tmpimg, [pts], color=[255, 255,255])
        # cv2.imwrite("05.jpg", tmpimg) # 
        new_segments = new_segs   # 
        if kind == "obb":
            obb_bbox = polyline_to_obb(new_segments)
            new_segments = obb_bbox
            
    return new_segments

def apply_transform_with_segments_and_bbox(
    image: np.ndarray,
    transform: A.BasicTransform,
    segments: list[tuple[float, float]],
    bbox: list[float],
    params: dict = None,
    kind: str = None,
) -> tuple[np.ndarray, list[tuple[float, float]], list[float]]:
    """
    画像、segments、BBOXに変換を適用する。
    keypoints: (x, y) タプルのリスト
    bbox: [x_min, y_min, x_max, y_max] (pascal_voc format)
    戻り値: (変換後の画像, 変換後のkeypoints, 変換後のbbox)
    """
    composed = A.Compose(
        [transform],
        ### keypoint_params=A.SegmentsParams(format="xy", remove_invisible=False),
        bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"]),
    )
    # bboxにはclass_labelが必要
    bboxes = [bbox]
    class_labels = [0]

    result = composed(
        image=image, segments=segments, bboxes=bboxes, class_labels=class_labels
    )

    result['segments'] = segments
    seg_f = 0
    if "angle" in params:
        angle = params["angle"]
        if angle != 0 and angle != 360:
            seg_f = 1
    if "scale" in params:
        scale = params["scale"]
        if scale != 1.0:
            seg_f = 2
        # if scale > 1.0:
        #     print(" scale > 1.0 : ", scale ) # 
        #     ipdb.set_trace() # 
    if seg_f != 0:
        result["segments"] = rotate_scale_segment(image, segments, result['bboxes'], class_labels, composed, seg_f, kind) 

    new_bbox = list(result["bboxes"][0]) if result["bboxes"] else []
    return result["image"], result["segments"], new_bbox

def build_transform(name: str, params: dict = None) -> A.BasicTransform:
    """
    変換名とパラメータから Albumentations の変換オブジェクトを生成する。
    対応する変換名:
      grayscale, clahe, rotate, scale, brightness_contrast,
      gamma, tone_curve, hue_saturation_value
    """
    if params is None:
        params = {}

    transforms = {
        "grayscale": grayscale,
        "clahe": clahe,
        "rotate": rotate,
        "scale": scale,
        "brightness_contrast": brightness_contrast,
        "gamma": gamma,
        "tone_curve": tone_curve,
        "hue_saturation_value": hue_saturation_value,
    }

    if name not in transforms:
        raise ValueError(f"Unknown transform: {name}")

    return transforms[name](**params)


def transform_image_with_targets(
    image: np.ndarray,
    name: str,
    params: dict = None,
    kind: str = None,
    keypoints: list[tuple[float, float]] = None,
    segments: list[tuple[float, float]] = None,
    bbox: list[float] = None,
)  -> tuple[np.ndarray, list[tuple[float, float]] | list[tuple[float, float]] | None, list[float] | None]:
    """
    画像 + keypoints + bbox を単一対象に対して変換する。
    データ形式（COCO JSON / pose_inp CSV 等）に依存しない。

    引数:
      image: 入力画像
      name: 変換名（build_transformが対応する変換名）
      params: 変換パラメータ
      keypoints: [(x, y), ...] 形式のキーポイント列。Noneなら変換しない
      bbox: [x_min, y_min, x_max, y_max] (pascal_voc) のbbox。Noneなら変換しない

    戻り値:
      (transformed_image, new_keypoints, new_bbox)
      keypoints/bbox を渡さなかった側は None を返す。

    scale > 1.0 の場合は内部で calculate_crop_region + apply_scale_crop_transform を使う。
    """
    if params is None:
        params = {}

    # scale > 1.0 の特別処理（クロップ+リサイズ方式）
    if name == "scale" and params.get("scale", 1.0) > 1.0:
        scale_value = params["scale"]
        h, w = image.shape[:2]
        bboxes = [bbox] if bbox is not None else []
        kps_list = [keypoints] if keypoints is not None else []
        segs_list = [segments] if segments is not None else []
        crop_region = calculate_crop_region(w, h, scale_value, bboxes, kps_list, segs_list)
        return apply_scale_crop_transform(
            image, w, h, crop_region, params, kind, keypoints=keypoints, bbox=bbox, segments=segments
        )

    transform = build_transform(name, params)

    if keypoints is None and bbox is None and segments is None:
        # 画像のみ変換
        return apply_transform(image, transform), None, None, None

    if keypoints is not None and bbox is not None:
        image, keypoints, new_bbox = apply_transform_with_keypoints_and_bbox(
            image, transform, keypoints, bbox)
        return image, keypoints, new_bbox, segments
    if segments is not None and bbox is not None:
        image, new_segments, new_bbox = apply_transform_with_segments_and_bbox( image, transform, segments, bbox, params, kind )
        return image, keypoints, new_bbox, new_segments

    # keypoints / bbox のいずれか片方のみ
    compose_kwargs = {}
    call_kwargs = {"image": image}
    if keypoints is not None:
        compose_kwargs["keypoint_params"] = A.KeypointParams(
            format="xy", remove_invisible=False
        )
        call_kwargs["keypoints"] = keypoints
    if segments is not None:
        compose_kwargs["segment_params"] = A.SegmentParams(
            format="xy", remove_invisible=False
        )
        call_kwargs["segments"] = segments
    if bbox is not None:
        compose_kwargs["bbox_params"] = A.BboxParams(
            format="pascal_voc", label_fields=["class_labels"]
        )
        call_kwargs["bboxes"] = [bbox]
        call_kwargs["class_labels"] = [0]

    composed = A.Compose([transform], **compose_kwargs)
    result = composed(**call_kwargs)

    new_keypoints = result["keypoints"] if keypoints is not None else None
    new_segments = result["segments"] if segments is not None else None
    new_bbox = None
    if bbox is not None:
        new_bbox = list(result["bboxes"][0]) if result["bboxes"] else []
    return result["image"], new_keypoints, new_bbox, new_segments


def apply_transforms_pipeline(image: np.ndarray, transform_list: list) -> np.ndarray:
    """画像のみを対象に複数の変換を順次適用する後方互換ヘルパ。"""
    for transform_cfg in transform_list:
        name = transform_cfg["name"]
        params = transform_cfg.get("params", {})
        image, _, _, _ = transform_image_with_targets(image, name, params, "")
    return image
