# ------------------------------------------------------------------------
# Deformable DETR
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# ------------------------------------------------------------------------

"""
COCO dataset which returns image_id for evaluation.

Mostly copy-paste from https://github.com/pytorch/vision/blob/13b35ff/references/detection/coco_utils.py
"""
from pathlib import Path

import torch
import torch.utils.data
from pycocotools import mask as coco_mask
import functools
print = functools.partial(print, flush=True)
from .torchvision_datasets import CocoDetection as TvCocoDetection
from util.misc import get_local_rank, get_local_size
import datasets.transforms as T
import numpy as np
from util.poly_ops import resort_corners, remove_duplicate_coordinates
import math


class CocoDetection(TvCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, return_masks, poly_length, cache_mode=False, local_rank=0, local_size=1):
        super(CocoDetection, self).__init__(img_folder, ann_file,
                                            cache_mode=cache_mode, local_rank=local_rank, local_size=local_size)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks, poly_length)

    def __getitem__(self, idx):
        img, target = super(CocoDetection, self).__getitem__(idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}

        img, target = self.prepare(img, target)

        if self._transforms is not None:
            img, target = self._transforms(img, target)
        return img, target


def convert_coco_poly_to_mask(segmentations, height, width):
    masks = []
    for polygons in segmentations:
        rles = coco_mask.frPyObjects(polygons, height, width)
        mask = coco_mask.decode(rles)
        if len(mask.shape) < 3:
            mask = mask[..., None]
        mask = torch.as_tensor(mask, dtype=torch.uint8)
        mask = mask.any(dim=2)
        masks.append(mask)
    if masks:
        masks = torch.stack(masks, dim=0)
    else:
        masks = torch.zeros((0, height, width), dtype=torch.uint8)
    return masks

def convert_fixed_length_polygon(polys, poly_length):
    corner_lengths = []
    corner_coords = []
    corner_labels = []
    # polys = np.array(polys)
    for poly in polys:

        corners = poly[0]
        corners = torch.tensor(corners)   # , device=device
        corner_lengths.append(len(corners))

        corners_pad = torch.zeros(poly_length * 2)   # , device=device
        if len(corners) > len(corners_pad):
            partial_cor = corners[:len(corners_pad)]
            corners_pad[:len(corners)] = partial_cor
        else:
            corners_pad[:len(corners)] = corners

        labels = torch.ones(int(len(corners) / 2), dtype=torch.int64)   # .to(device)
        labels_pad = torch.zeros(poly_length)   # , device=device
        if len(labels) > len(labels_pad):
            partial_lab = labels[:len(labels_pad)]
            labels_pad[:len(labels)] = partial_lab
        else:
            labels_pad[:len(labels)] = labels
        corner_coords.append(corners_pad)
        corner_labels.append(labels_pad)

    pt_coord = torch.stack(corner_coords)
    pt_cls = torch.stack(corner_labels)
    pt_length = torch.tensor(corner_lengths)

    return pt_coord, pt_cls, pt_length

def interpolate_points(p1, p2, num_points):
    dx = (p2[0] - p1[0]) / (num_points + 1)
    dy = (p2[1] - p1[1]) / (num_points + 1)
    new_points =  [(p1[0] + i * dx, p1[1] + i * dy) for i in range(1, num_points + 1)]
    return [coord for sub_tuple in new_points for coord in sub_tuple]

def subtract_largest_n(lst, n):
    if not lst or n <= 0:
        return lst

    # 构建索引-值对应的字典
    index_value = {i: val for i, val in enumerate(lst)}
    # 对字典按值降序排序，得到索引列表
    sorted_indices = sorted(index_value, key=lambda x: index_value[x], reverse=True)

    for i in range(n):
        if i < len(sorted_indices):  # 确保不越界
            idx = sorted_indices[i]
            lst[idx] -= 1

    return lst

def add_smallest_n(lst, n):
    if not lst or n <= 0:
        return lst

    # 构建索引-值对应的字典
    index_value = {i: val for i, val in enumerate(lst)}
    # 对字典按值升序排序，得到索引列表
    sorted_indices = sorted(index_value, key=lambda x: index_value[x])

    for i in range(n):
        if i < len(sorted_indices):  # 确保不越界
            idx = sorted_indices[i]
            lst[idx] += 1

    return lst

def polygon_interpolation(points, fill_length):
    if len(points) > fill_length*2:
        points = points[:2*fill_length]
    new_points_length = fill_length-(len(points)/2)   # num

    total_length = 0
    length_list = []
    point_list = []
    for i in range(0, len(points), 2):
        p1 = (points[i], points[i + 1])
        next_i = (i + 2) % len(points)
        p2 = (points[next_i], points[next_i + 1])
        dist = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
        total_length += dist
        length_list.append(dist)
        point_list.append(list(p1))
    # if total_length < 1:
    #     print(points, length_list)
    num_insertions_list = []
    for i in range(len(point_list)):
        dist = length_list[i]
        num_insertions = round(new_points_length * dist / total_length)
        num_insertions_list.append(num_insertions)

    if sum(num_insertions_list) > new_points_length:
        out_p = int(sum(num_insertions_list) - new_points_length)
        num_insertions_list = subtract_largest_n(num_insertions_list, out_p)
    if sum(num_insertions_list) < new_points_length:
        out_p = int(new_points_length - sum(num_insertions_list))
        num_insertions_list = add_smallest_n(num_insertions_list, out_p)
    assert sum(num_insertions_list) == new_points_length

    # print(num_insertions_list)
    inserted_points = []
    for i in range(len(point_list)):
        next_idx = (i+1) % len(point_list)
        p1, p2 = point_list[i], point_list[next_idx]
        num_insertions = num_insertions_list[i]
        insert_points = interpolate_points(p1, p2, num_insertions)
        inserted_points.append(insert_points)

    output = []
    labels = []
    for i in range(int((len(points)/2))):
        p1 = point_list[i]
        output.append(p1)
        labels.append(1.0)
        sampled_points = np.array(inserted_points[i]).reshape(-1, 2).tolist()
        output.extend(sampled_points)
        labels.extend([0.0 for _ in range(len(sampled_points))])

    # return output, labels
    return np.array(output).flatten().tolist(), labels

def get_fixed_length_polygon(segm_list, fixed_length):
    corner_lengths = []
    corner_coords = []
    corner_labels = []
    for segm in segm_list:
        if len(segm[0]) < 3:
            corner_coords.append(torch.zeros(2*fixed_length))
            corner_labels.append(torch.zeros(fixed_length))
            corner_lengths.append(torch.zeros(1))
        else:
            coords, labels = polygon_interpolation(segm[0], fixed_length)
            lengths = 2*sum(labels)
            corner_coords.append(torch.tensor(coords))
            corner_labels.append(torch.tensor(labels))
            corner_lengths.append(torch.tensor(lengths))

    pt_coord = torch.stack(corner_coords)
    pt_cls = torch.stack(corner_labels)
    pt_length = torch.tensor(corner_lengths, dtype=torch.int64)

    return pt_coord, pt_cls, pt_length

class ConvertCocoPolysToMask(object):
    def __init__(self, return_masks=False, poly_length=40):
        self.return_masks = return_masks
        self.poly_length = poly_length

    def __call__(self, image, target):
        w, h = image.size

        image_id = target["image_id"]
        image_id = torch.tensor([image_id])

        anno_ = target["annotations"]

        anno__ = [obj for obj in anno_ if 'iscrowd' not in obj or obj['iscrowd'] == 0]
        anno = [obj for obj in anno__ if len(remove_duplicate_coordinates(obj['segmentation'][0])) >= 6]
        if len(anno) < 1:
            anno = anno__

        boxes = [obj["bbox"] for obj in anno]
        # guard against no boxes via resizing
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)

        classes = [obj["category_id"] for obj in anno]
        classes = torch.tensor(classes, dtype=torch.int64)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

            for segm_idx in range(len(segmentations)):

                duplicated_segm = remove_duplicate_coordinates(segmentations[segm_idx][0])
                segmentations[segm_idx][0] = resort_corners(duplicated_segm)

            # pt_coord, pt_cls, pt_length = convert_fixed_length_polygon(segmentations, poly_length=self.poly_length)
            pt_coord, pt_cls, pt_length = get_fixed_length_polygon(segmentations, fixed_length=self.poly_length)

        keypoints = None
        if anno and "keypoints" in anno[0]:
            keypoints = [obj["keypoints"] for obj in anno]
            keypoints = torch.as_tensor(keypoints, dtype=torch.float32)
            num_keypoints = keypoints.shape[0]
            if num_keypoints:
                keypoints = keypoints.view(num_keypoints, -1, 3)

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        if torch.sum(keep) > 1:
            boxes = boxes[keep]
            classes = classes[keep]
            if self.return_masks:
                masks = masks[keep]
                pt_cls = pt_cls[keep]
                pt_coord = pt_coord[keep]
                pt_length = pt_length[keep]


        if keypoints is not None:
            keypoints = keypoints[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
            target['pt_cls'] = pt_cls
            target['pt_coord'] = pt_coord
            target['pt_length'] = pt_length
        target["image_id"] = image_id
        if keypoints is not None:
            target["keypoints"] = keypoints

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target


def make_coco_transforms(image_set):

    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]   ###
    max_size = 1333   ###
    # for Swin-L
    # scales = [416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896, 928, 960, 992, 1024, 1056, 1088]

    if image_set == 'train':
        return T.Compose([
            # T.RandomHorizontalFlip(p=0.5),
            # T.Compose([
            #     T.RandomResize([400, 500, 600]),
            #     T.RandomSizeCrop(300, 300),
            # ]),
            #T.RandomResize([(max_size, max(scales))]),   ###
            # T.RandomResize(scales, max_size=1333),
            # T.RandomSelect(
            #     T.RandomResize(scales, max_size=1333),
            #     T.Compose([
            #         T.RandomResize([400, 500, 600]),
            #         T.RandomSizeCrop(384, 600),
            #         T.RandomResize(scales, max_size=1333),
            #     ])
            # ),
            normalize,
        ])

    if image_set in ['val', 'test']:
        return T.Compose([
            #T.RandomResize([800], max_size=1333),
            normalize,
        ])
    # for Swin-L
    # if image_set in ['val', 'test']:
    #     return T.Compose([
    #         T.RandomResize([1088], max_size=1333),
    #         normalize,
    #     ])

    raise ValueError(f'unknown {image_set}')


def build(image_set, args):
    root = Path(args.coco_path)
    assert root.exists(), f'provided COCO path {root} does not exist'
    mode = 'instances'
    PATHS = {
        "train": (root / "train", root / "annotations" / f'train-small+++.json'),
        "val": (root / "val", root / "annotations" / f'val-small+++.json'),
        'test': (root / "test", root / "annotations" / 'val-small+++.json'),
    }

    if args.eval and args.test:
        print('Inference on test-dev.')
        image_set = 'test'

    img_folder, ann_file = PATHS[image_set]
    dataset = CocoDetection(img_folder, ann_file, transforms=make_coco_transforms(image_set), return_masks=args.masks, poly_length=args.gt_poly_len,
                            cache_mode=args.cache_mode, local_rank=get_local_rank(), local_size=get_local_size())
    return dataset
