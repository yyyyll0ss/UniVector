from pathlib import Path

import torch
import torch.utils.data

from pycocotools.coco import COCO
from PIL import Image
import cv2

from util.poly_ops import resort_corners, remove_duplicates
from detectron2.data import transforms as T
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
import numpy as np
import os
from copy import deepcopy
from pycocotools import mask as coco_mask
from util.poly_ops import resort_corners, remove_duplicate_coordinates, uniform_pad
from detectron2.data.detection_utils import annotations_to_instances, transform_instance_annotations
from detectron2.structures import BoxMode

import os
from pathlib import Path
import numpy as np
import torch
import torch.utils.data
from .torchvision_datasets import CocoDetection as TvCocoDetection
from PIL import Image
from pycocotools import mask as coco_mask
from util.poly_ops import resort_corners, remove_duplicate_coordinates, uniform_pad
import datasets.transforms_coco as T

__all__ = ['build']

class CocoDetection(TvCocoDetection):
    def __init__(self, img_folder, ann_file, transforms, return_masks, poly_length, cache_mode=False, local_rank=0, local_size=1):
        super(CocoDetection, self).__init__(img_folder, ann_file, cache_mode=cache_mode, local_rank=local_rank, local_size=local_size)
        self._transforms = transforms
        self.prepare = ConvertCocoPolysToMask(return_masks, poly_length)

    def __getitem__(self, idx):
        img, target = super(CocoDetection, self).__getitem__(idx)
        # convert to single channel
        img = img.convert('L')
        # select proper classes
        target = [t for t in target if t['category_id'] not in [16, 17]]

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

        classes = [1 for obj in anno if obj["category_id"] < 16]   # two classes
        classes = torch.tensor(classes, dtype=torch.int64)

        # SceneCAD annotations describe room boundaries as COCO polygons.  COCO
        # polygons do not need to repeat the first vertex at the end, so they
        # must not be inferred as polylines from endpoint equality.
        vector_type_list = ['polygon'] * len(anno)

        if self.return_masks:
            segmentations = [obj["segmentation"] for obj in anno]
            masks = convert_coco_poly_to_mask(segmentations, h, w)

            for segm_idx in range(len(segmentations)):
                duplicated_segm = remove_duplicate_coordinates(segmentations[segm_idx][0])
                segmentations[segm_idx][0] = resort_corners(duplicated_segm)

            # pt_coord, pt_cls, pt_length = convert_fixed_length_polygon(segmentations, poly_length=self.poly_length)
            # pt_coord_1, pt_cls_1, pt_length_1 = get_fixed_length_polygon(segmentations, fixed_length=self.poly_length)
            pt_coord, pt_cls, pt_length = uniform_pad(
                segmentations,
                fixed_length=self.poly_length,
                type_list=vector_type_list,
            )

        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        if torch.sum(keep) > 1:
            boxes = boxes[keep]
            classes = classes[keep]
            if self.return_masks:
                masks = masks[keep]
                pt_cls = pt_cls[keep]
                pt_coord = pt_coord[keep]
                pt_length = pt_length[keep]

        target = {}
        target["boxes"] = boxes
        target["labels"] = classes
        if self.return_masks:
            target["masks"] = masks
            target['pt_cls'] = pt_cls
            target['pt_coord'] = pt_coord
            target['pt_length'] = pt_length
        target["image_id"] = image_id

        # for conversion to coco api
        area = torch.tensor([obj["area"] for obj in anno])
        iscrowd = torch.tensor([obj["iscrowd"] if "iscrowd" in obj else 0 for obj in anno])
        target["area"] = area[keep]
        target["iscrowd"] = iscrowd[keep]

        target["orig_size"] = torch.as_tensor([int(h), int(w)])
        target["size"] = torch.as_tensor([int(h), int(w)])

        return image, target

def make_coco_transforms(image_set, fix_size=False, strong_aug=False, args=None):
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # config the params for data aug
    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
    max_size = 1333
    scales2_resize = [400, 500, 600]
    scales2_crop = [384, 600]

    # update args from config files
    scales = getattr(args, 'data_aug_scales', scales)
    max_size = getattr(args, 'data_aug_max_size', max_size)
    scales2_resize = getattr(args, 'data_aug_scales2_resize', scales2_resize)
    scales2_crop = getattr(args, 'data_aug_scales2_crop', scales2_crop)

    # resize them
    data_aug_scale_overlap = getattr(args, 'data_aug_scale_overlap', None)
    if data_aug_scale_overlap is not None and data_aug_scale_overlap > 0:
        data_aug_scale_overlap = float(data_aug_scale_overlap)
        scales = [int(i * data_aug_scale_overlap) for i in scales]
        max_size = int(max_size * data_aug_scale_overlap)
        scales2_resize = [int(i * data_aug_scale_overlap) for i in scales2_resize]
        scales2_crop = [int(i * data_aug_scale_overlap) for i in scales2_crop]
    datadict_for_print = {
        'scales': scales,
        'max_size': max_size,
        'scales2_resize': scales2_resize,
        'scales2_crop': scales2_crop
    }
    if image_set == 'train':
        if fix_size:
            return T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomResize([(max_size, max(scales))]),
                normalize,
            ])

        return T.Compose([
            # T.RandomHorizontalFlip(),
            # T.RandomVerticalFlip(),
            # T.RandomSelect(
            #     T.RandomResize(scales, max_size=max_size),
            #     T.Compose([
            #         T.RandomResize(scales2_resize),
            #         T.RandomSizeCrop(*scales2_crop),
            #         T.RandomResize(scales, max_size=max_size),
            #     ])
            # ),
            normalize,
        ])


    if image_set in ['val', 'test']:
        return T.Compose([
            # T.RandomResize([max(scales)], max_size=max_size),
            normalize,
        ])

    raise ValueError(f'unknown {image_set}')

def build(image_set, args):
    root = Path(args.coco_path)
    assert root.exists(), f'provided data path {root} does not exist'

    PATHS = {
        "train": (root / "train", root / "annotations" / 'train.json'),
        "val": (root / "val", root / "annotations" / 'val.json'),
        "test": (root / "test", root / "annotations" / 'val.json')
    }

    img_folder, ann_file = PATHS[image_set]
    
    # dataset = MultiPoly(img_folder, ann_file, transforms=make_poly_transforms(image_set), semantic_classes=-1,
    #                     poly_length=args.gt_poly_len)
    dataset = CocoDetection(img_folder, ann_file, transforms=make_coco_transforms(image_set, strong_aug=args.strong_aug),
                            return_masks=args.masks, poly_length=args.gt_poly_len)
    
    return dataset
