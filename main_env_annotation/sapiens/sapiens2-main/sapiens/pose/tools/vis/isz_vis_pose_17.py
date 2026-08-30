# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
from sapiens.pose.evaluators import nms
from sapiens.pose.models import init_model
from tqdm import tqdm
from transformers import DetrForObjectDetection, DetrImageProcessor
import csv

from pose_render_utils import visualize_keypoints

# DETR — COCO person = label 1.
_detector_cache: dict = {}

def _read_bboxes(image, image_name, bbox_path):
    print("read_bbox")
    bboxes = []
    img_h, img_w = image.shape[:2]
    basename, _ = os.path.splitext(image_name)
    fname = os.path.join(bbox_path, basename+".txt")
    try :
       with open(fname, "r") as rfp:
            csv_reader = csv.reader(rfp, delimiter=" ", doublequote=False, lineterminator="\r\n", quotechar='"', skipinitialspace=True)
            for i, t_rows in enumerate(csv_reader):
                # class_no = int(t_rows[0])
                cx = float(t_rows[1])
                cy = float(t_rows[2])
                bw = float(t_rows[3])
                bh = float(t_rows[4])
                x1 = (cx - (bw/2)) * img_w
                y1 = (cy - (bh/2)) * img_h
                x2 = (cx + (bw/2)) * img_w
                y2 = (cy + (bh/2)) * img_h
                bboxes.append([x1, y1, x2, y2])
    except Exception as e:
        print(f"[isz_vis_pose] bbox failed on {image_name}: {e}")
    bboxes = np.array(bboxes)
    return bboxes

def _get_detector(device, ckpt_dir):
    if "model" not in _detector_cache:
        _detector_cache["proc"] = DetrImageProcessor.from_pretrained(ckpt_dir)
        _detector_cache["model"] = (
            DetrForObjectDetection.from_pretrained(ckpt_dir).eval().to(device)
        )
    return _detector_cache["proc"], _detector_cache["model"]


def _detect_persons(image_bgr: np.ndarray, args) -> np.ndarray:
    proc, model = _get_detector(args.device, args.det_checkpoint)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    inputs = proc(images=pil_img, return_tensors="pt").to(args.device)
    with torch.no_grad():
        outputs = model(**inputs)
    target_sizes = torch.tensor([image_rgb.shape[:2]], device=args.device)
    results = proc.post_process_object_detection(
        outputs, target_sizes=target_sizes, threshold=args.bbox_thr
    )[0]
    person_mask = results["labels"] == 1
    boxes = results["boxes"][person_mask].cpu().numpy()
    scores = results["scores"][person_mask].cpu().numpy().reshape(-1, 1)
    bboxes = np.concatenate([boxes, scores], axis=1)
    bboxes = bboxes[nms(bboxes, args.nms_thr), :4]  # B x 4; x1, y1, x2, y2
    if len(bboxes) == 0:
        h, w = image_rgb.shape[:2]
        bboxes = np.array([[0, 0, w - 1, h - 1]], dtype=np.float32)
    return bboxes


def process_one_image(args, image_name, image, model):
    if args.bbox_path is None:
        bboxes = _detect_persons(image, args)
        type_f = 0
    else:
        bboxes = _read_bboxes(image, image_name, args.bbox_path)
        type_f = 1
    print( "bboxes:", bboxes ) # dbg

    inputs_list = []
    data_samples_list = []
    for bbox in bboxes:
        data_info = dict(img=image)
        data_info["bbox"] = bbox[None]  # shape (1, 4)
        data_info["bbox_score"] = np.ones(1, dtype=np.float32)  # shape (1,)
        data = model.pipeline(data_info)
        data = model.data_preprocessor(data)
        inputs_list.append(data["inputs"])
        data_samples_list.append(data["data_samples"])

    inputs = torch.cat(inputs_list, dim=0)  # B x 3 x H x W
    with torch.no_grad():
        pred = model(inputs)  # B x 3 x H x W
        if model.cfg.val_cfg is not None and model.cfg.val_cfg.get("flip_test", False):
            pred_flipped = model(inputs.flip(-1))  # B x 3 x H x W
            pred_flipped = pred_flipped.flip(-1)  ## B x K x heatmap_H x heatmap_W
            flip_indices = model.pose_metainfo["flip_indices"]
            assert len(flip_indices) == pred_flipped.shape[1]  ## K
            pred_flipped = pred_flipped[:, flip_indices]
            pred = (pred + pred_flipped) / 2.0

    # ------------------------------------------
    pred = pred.cpu().numpy()  ## B x K x heatmap_H x heatmap_W
    keypoints = []
    keypoint_scores = []
    for i, data_samples in enumerate(data_samples_list):
        keypoints_i, keypoint_scores_i = model.codec.decode(pred[i])
        input_size = data_samples["meta"]["input_size"]  ## 1 x 2, 768 x 1024
        bbox_center = data_samples["meta"]["bbox_center"]  ## 1 x 2
        bbox_scale = data_samples["meta"]["bbox_scale"]  ## 1 x 2

        keypoints_i = (
            keypoints_i / input_size * bbox_scale + bbox_center - 0.5 * bbox_scale
        )
        keypoints.append(keypoints_i[0])  ## remove fake batch dim
        keypoint_scores.append(keypoint_scores_i[0])  ## remove fake batch dim

    return keypoints, keypoint_scores, bboxes


# -------------------------------------------------------------------------------
def main():
    parser = ArgumentParser()
    parser.add_argument("det_checkpoint", help="Local DETR snapshot directory")
    parser.add_argument("config", help="Config file")
    parser.add_argument("checkpoint", help="Checkpoint file")
    parser.add_argument("--input", help="Input image dir")
    parser.add_argument("--output", default=None, help="Path to output dir")
    parser.add_argument("--device", default="cuda:0", help="Device used for inference")
    parser.add_argument(
        "--radius", type=int, default=3, help="Keypoint radius for visualization"
    )
    parser.add_argument(
        "--thickness", type=int, default=1, help="Link thickness for visualization"
    )
    parser.add_argument(
        "--kpt-thr", type=float, default=0.3, help="Visualizing keypoint thresholds"
    )
    parser.add_argument(
        "--bbox-thr", type=float, default=0.3, help="Bounding box score threshold"
    )
    parser.add_argument(
        "--nms-thr", type=float, default=0.3, help="IoU threshold for bounding box NMS"
    )
    parser.add_argument(
        "--no-save-json",
        action="store_true",
        help="Disable saving per-video predictions JSON (saved by default).",
    )
    parser.add_argument(
        "--predictions-name",
        default=None,
        help="Override predictions JSON filename (used by helper for per-chunk writes).",
    )
    parser.add_argument("--bbox_path", default=None, help="Path to bbox dir")

    args = parser.parse_args()

    model = init_model(args.config, args.checkpoint, device=args.device)
    os.makedirs(args.output, exist_ok=True)

    ## add pose metainfo to model
    num_keypoints = model.cfg.num_keypoints
    if num_keypoints == 308:
        model.pose_metainfo = parse_pose_metainfo(
            dict(from_file="configs/_base_/keypoints308.py")
        )

    codec_type = model.cfg.codec.pop("type")
    assert codec_type == "UDPHeatmap", "Only support UDPHeatmap"
    model.codec = UDPHeatmap(**model.cfg.codec)

    # warm up the bbox detector
    _get_detector(args.device, args.det_checkpoint)

    if os.path.isdir(args.input):
        input_dir = args.input
        image_names = [
            name
            for name in sorted(os.listdir(input_dir))
            if name.endswith((".jpg", ".png", ".jpeg"))
        ]
    else:
        with open(args.input, "r") as f:
            image_paths = [line.strip() for line in f if line.strip()]
        image_names = [os.path.basename(path) for path in image_paths]
        input_dir = os.path.dirname(image_paths[0])

    frames_records = []
    image_size = None
    num_keypoints_seen = None

    # =====================================================================
    # COCO (YOLOv11対応 17点) 用の定義
    # =====================================================================
    coco_17_names = [
        "nose", "left_eye", "right_eye", "left_ear", "right_ear",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_hip", "right_hip",
        "left_knee", "right_knee", "left_ankle", "right_ankle"
    ]

    # COCO用の骨格（線を引くための繋がり、0インデックス）
    coco_skeleton = [
        [15, 13], [13, 11], [16, 14], [14, 12], [11, 12],
        [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9],
        [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4],
        [3, 5], [4, 6]
    ]

    # 17点用のカラーパレット (RGB)
    coco_kpt_color = [
        (255, 50, 50), (255, 50, 50), (255, 50, 50), (255, 50, 50), (255, 50, 50), # 顔(赤)
        (50, 255, 50), (50, 50, 255), (50, 255, 50), (50, 50, 255),                # 肩/肘(左緑/右青)
        (50, 255, 50), (50, 50, 255), (50, 255, 50), (50, 50, 255),                # 手首/腰(左緑/右青)
        (50, 255, 50), (50, 50, 255), (50, 255, 50), (50, 50, 255)                 # 膝/足首(左緑/右青)
    ]
    coco_link_color = [
        (50, 255, 50), (50, 255, 50), # 左脚
        (50, 50, 255), (50, 50, 255), # 右脚
        (255, 255, 50),               # 腰線
        (50, 255, 50), (50, 50, 255), # 左/右胴体
        (255, 255, 50),               # 肩線
        (50, 255, 50), (50, 50, 255), # 左/右上腕
        (50, 255, 50), (50, 50, 255), # 左/右前腕
        (255, 50, 50), (255, 50, 50), (255, 50, 50), # 顔
        (255, 50, 50), (255, 50, 50),
        (255, 50, 50), (255, 50, 50)
    ]
    # =====================================================================

    for image_name in tqdm(image_names, total=len(image_names)):
        image_path = os.path.join(input_dir, image_name)
        image = cv2.imread(image_path)

        # try:
        if True:
            keypoints, keypoint_scores, bboxes = process_one_image(args, image_name, image, model)
        # except Exception as e:
        else:
            print(f"[vis_pose] inference failed on {image_name}: {e}")
            continue

        if image_size is None:
            image_size = [int(image.shape[0]), int(image.shape[1])]

        # =====================================================================
        # 308点 -> 17点 抽出処理 (画像描画とTXT出力の両方に適用)
        # =====================================================================
        kpt_name2id = model.pose_metainfo.get("keypoint_name2id", {})
        coco_keypoints = []
        coco_scores = []

        for kpts, scores in zip(keypoints, keypoint_scores):
            new_kpts = []
            new_scores = []
            for i, name in enumerate(coco_17_names):
                if name in kpt_name2id:
                    idx = kpt_name2id[name]
                else:
                    if len(kpts) == 308:
                        fallback_308 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 9, 10, 11, 12, 13, 14]
                        idx = fallback_308[i]
                    else:
                        idx = i

                if idx < len(kpts):
                    new_kpts.append(kpts[idx])
                    new_scores.append(scores[idx])
                else:
                    new_kpts.append([0.0, 0.0])
                    new_scores.append(0.0)
            
            # ValueErrorを防ぐため、リストの要素としてNumpy配列を追加
            coco_keypoints.append(np.array(new_kpts))
            coco_scores.append(np.array(new_scores))
            
        if num_keypoints_seen is None and len(coco_keypoints) > 0:
            num_keypoints_seen = int(coco_keypoints[0].shape[0])

        # =====================================================================
        # 画像描画 (17点の骨格データで描画)
        # =====================================================================
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 可視性フラグもNumpyによる一括変換を避け、リスト内包表記で安全に生成
        vis_mask = [np.ones_like(scores, dtype=bool) for scores in coco_scores]

        vis_image_rgb = visualize_keypoints(
            image=image_rgb,
            keypoints=coco_keypoints,
            keypoints_visible=vis_mask,
            keypoint_scores=coco_scores,
            radius=args.radius,
            thickness=args.thickness,
            kpt_thr=args.kpt_thr,
            skeleton=coco_skeleton,      
            kpt_color=coco_kpt_color,    
            link_color=coco_link_color,  
        )
        vis_image = cv2.cvtColor(vis_image_rgb, cv2.COLOR_RGB2BGR)
        save_path = os.path.join(args.output, image_name)
        cv2.imwrite(save_path, vis_image)

        # =====================================================================
        # TXTファイル出力 (YOLOv11 Pose フォーマット)
        # =====================================================================
        txt_filename = os.path.splitext(image_name)[0] + ".txt"
        txt_filepath = os.path.join(args.output, txt_filename)
        img_h, img_w = image_size

        with open(txt_filepath, "w") as f_txt:
            for kpts, scores, bbox in zip(coco_keypoints, coco_scores, bboxes):
                x1, y1, x2, y2 = bbox[:4]

                # Bounding Box
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / img_w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / img_h))
                bw = max(0.0, min(1.0, (x2 - x1) / img_w))
                bh = max(0.0, min(1.0, (y2 - y1) / img_h))

                yolo_line = [0, cx, cy, bw, bh]

                for kp, score in zip(kpts, scores):
                    kx = max(0.0, min(1.0, kp[0] / img_w))
                    ky = max(0.0, min(1.0, kp[1] / img_h))
                    visibility = 2 if score > args.kpt_thr else 0
                    yolo_line.extend([kx, ky, visibility])

                f_txt.write(" ".join([f"{v:.6f}" if isinstance(v, float) else str(v) for v in yolo_line]) + "\n")

        # =====================================================================
        # JSONファイルへの書き込み
        # =====================================================================
        if not args.no_save_json:
            try:
                instances = []
                for kpts, scores, bbox in zip(coco_keypoints, coco_scores, bboxes):
                    instances.append({
                        "bbox": [float(v) for v in np.asarray(bbox).reshape(-1)[:4]],
                        "keypoints": np.asarray(kpts, dtype=float).tolist(),
                        "keypoint_scores": np.asarray(scores, dtype=float).reshape(-1).tolist(),
                    })
                frames_records.append({
                    "image_name": image_name,
                    "instances": instances,
                })
            except Exception as e:
                print(f"[vis_pose] json record failed on {image_name}: {e}")

    if not args.no_save_json:
        nn = os.path.basename(os.path.normpath(args.output))
        parent_nn = os.path.basename(os.path.dirname(os.path.normpath(args.output)))
        video_label = parent_nn if nn.endswith("_output") else nn
        json_filename = args.predictions_name or f"{video_label}_predictions.json"
        json_path = os.path.join(args.output, json_filename)
        payload = {
            "video": video_label,
            "image_size": image_size,
            "num_keypoints": num_keypoints_seen,
            "kpt_thr_used": float(args.kpt_thr),
            "frames": frames_records,
        }
        with open(json_path, "w") as f:
            json.dump(payload, f)
        print(f"[vis_pose] wrote predictions: {json_path} ({len(frames_records)} frames)")


if __name__ == "__main__":
    main()

