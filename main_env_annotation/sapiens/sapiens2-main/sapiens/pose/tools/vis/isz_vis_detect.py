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

from pose_render_utils import visualize_keypoints

# DETR — COCO person = label 1.
_detector_cache: dict = {}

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


def process_one_image(args, image):
    bboxes = _detect_persons(image, args)
    return bboxes

# -------------------------------------------------------------------------------
def main():
    parser = ArgumentParser()
    parser.add_argument("det_checkpoint", help="Local DETR snapshot directory")
    parser.add_argument("--input", help="Input image dir")
    parser.add_argument("--output", default=None, help="Path to output dir")
    parser.add_argument("--device", default="cuda:0", help="Device used for inference")

    parser.add_argument(
        "--bbox-thr", type=float, default=0.3, help="Bounding box score threshold"
    )
    parser.add_argument(
        "--nms-thr", type=float, default=0.3, help="IoU threshold for bounding box NMS"
    )

    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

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

    for image_name in tqdm(image_names, total=len(image_names)):
        # print( "image name : ", image_name)
        image_path = os.path.join(input_dir, image_name)
        image = cv2.imread(image_path)

        # try:
        if True:
            # keypoints, keypoint_scores, bboxes = process_one_image(args, image, model)
            bboxes = process_one_image(args, image)
        # except Exception as e:
        else:
            print(f"[vis_isz_detect] inference failed on {image_name}: {e}")
            continue

        # bbox 出力
        img_h, img_w = image.shape[:2]
        basename, _ = os.path.splitext(image_name)
        fname = os.path.join(args.output, basename+".txt")
        with open(fname, "w") as wfp:
            for bbox in bboxes:
                x1, y1, x2, y2 = bbox[:4]
                cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / img_w))
                cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / img_h))
                bw = max(0.0, min(1.0, (x2 - x1) / img_w))
                bh = max(0.0, min(1.0, (y2 - y1) / img_h))
                print(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:6f}", file=wfp)

if __name__ == "__main__":
    main()

