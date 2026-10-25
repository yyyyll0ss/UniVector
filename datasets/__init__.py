import torch.utils.data
import torchvision
from .coco import build as build_coco
from .coco_crowdai import build as build_crowdai
from .coco_stru3d import build as build_stru3d
from .coco_scenecad import build as build_scenecad
from .coco_topo_boundary import build as build_topo_boundary
from .coco_wireframe import build as build_wireframe
from .coco_challenge import build as build_challenge
from .coco_multi_vector import build as build_multi_vector
from .torchvision_datasets import CocoDetection

# def get_coco_api_from_dataset(dataset):
#     for _ in range(10):
#         if isinstance(dataset, torch.utils.data.Subset):
#             dataset = dataset.dataset
#     if isinstance(dataset, torchvision.datasets.CocoDetection):
#         return dataset.coco

def get_coco_api_from_dataset(dataset):
    for _ in range(10):
        # if isinstance(dataset, torchvision.datasets.CocoDetection):
        #     break
        if isinstance(dataset, torch.utils.data.Subset):
            dataset = dataset.dataset
    if isinstance(dataset, CocoDetection):
        return dataset.coco

def build_dataset(image_set, args):
    if args.dataset_file == 'coco':
        return build_coco(image_set, args)
    if args.dataset_file == "crowdai":
        return build_crowdai(image_set, args)
    if args.dataset_file == "stru3d":
        return build_stru3d(image_set, args)
    if args.dataset_file == "scenecad":
        return build_scenecad(image_set, args)
    if args.dataset_file == "topo_boundary":
        return build_topo_boundary(image_set, args)
    if args.dataset_file == "wireframe":
        return build_wireframe(image_set, args)
    if args.dataset_file == "york_urban":
        return build_wireframe(image_set, args)
    if args.dataset_file == "challenge":
        return build_challenge(image_set, args)
    if args.dataset_file == "multi_vector":
        return build_multi_vector(image_set, args)
    raise ValueError(f'dataset {args.dataset_file} not supported')
