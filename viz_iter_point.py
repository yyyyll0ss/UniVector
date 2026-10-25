# ------------------------------------------------------------------------
# Copyright (c) 2021 megvii-model. All Rights Reserved.
# ------------------------------------------------------------------------

import os
import numpy as np
import random
import argparse
import torch
import torchvision.transforms.functional as F
import cv2
from tqdm import tqdm
from pathlib import Path
from util.tool import load_model
from util.plot_utils import COCO_CATEGORIES
from main_uvm import get_args_parser    ###

import json
from detectron2.structures import Instances
from detectron2.utils.visualizer import ColorMode, Visualizer
from shapely.geometry import Polygon
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as Patches
import os.path as osp
from util.config import Config
import time
from statistics import mean, stdev
from pycocotools.coco import COCO
from matplotlib.colors import Normalize
from matplotlib.colors import LogNorm


np.random.seed(2020)
COLORS_10 = [(144, 238, 144), (178, 34, 34), (221, 160, 221), (0, 255, 0), (0, 128, 0), (210, 105, 30), (220, 20, 60),
             (192, 192, 192), (255, 228, 196), (50, 205, 50), (139, 0, 139), (100, 149, 237), (138, 43, 226),
             (238, 130, 238),
             (255, 0, 255), (0, 100, 0), (127, 255, 0), (255, 0, 255), (0, 0, 205), (255, 140, 0), (255, 239, 213),
             (199, 21, 133), (124, 252, 0), (147, 112, 219), (106, 90, 205), (176, 196, 222), (65, 105, 225),
             (173, 255, 47),
             (255, 20, 147), (219, 112, 147), (186, 85, 211), (199, 21, 133), (148, 0, 211), (255, 99, 71),
             (144, 238, 144),
             (255, 255, 0), (230, 230, 250), (0, 0, 255), (128, 128, 0), (189, 183, 107), (255, 255, 224),
             (128, 128, 128),
             (105, 105, 105), (64, 224, 208), (205, 133, 63), (0, 128, 128), (72, 209, 204), (139, 69, 19),
             (255, 245, 238),
             (250, 240, 230), (152, 251, 152), (0, 255, 255), (135, 206, 235), (0, 191, 255), (176, 224, 230),
             (0, 250, 154),
             (245, 255, 250), (240, 230, 140), (245, 222, 179), (0, 139, 139), (143, 188, 143), (255, 0, 0),
             (240, 128, 128),
             (102, 205, 170), (60, 179, 113), (46, 139, 87), (165, 42, 42), (178, 34, 34), (175, 238, 238),
             (255, 248, 220),
             (218, 165, 32), (255, 250, 240), (253, 245, 230), (244, 164, 96), (210, 105, 30)]

def split_by_labels_3(segmentation, scores, labels):
    # 初始化存储不同类别的结果
    # 1: Building 2: Road boundary 3: Center line
    split_data = {1: {'segmentation': [], 'scores': [], 'labels': []},
                  2: {'segmentation': [], 'scores': [], 'labels': []},
                  3: {'segmentation': [], 'scores': [], 'labels': []}}

    # 遍历所有数据，按照标签分类
    for seg_batch, score_batch, label_batch in zip(segmentation, scores, labels):
        seg_1_per_img, score_1_per_img, label_1_per_img = [], [], []
        seg_2_per_img, score_2_per_img, label_2_per_img = [], [], []
        seg_3_per_img, score_3_per_img, label_3_per_img = [], [], []

        for seg, score, label in zip(seg_batch, score_batch, label_batch):
            if int(label) == 1:
                seg_1_per_img.append(seg)
                score_1_per_img.append(score)
                label_1_per_img.append(label)
            elif int(label) == 2:
                seg_2_per_img.append(seg)
                score_2_per_img.append(score)
                label_2_per_img.append(label)
            elif int(label) == 3:
                seg_3_per_img.append(seg)
                score_3_per_img.append(score)
                label_3_per_img.append(label)

        # 只将有数据的分类项加入
        split_data[1]['segmentation'].append(seg_1_per_img)
        split_data[1]['scores'].append(score_1_per_img)
        split_data[1]['labels'].append(label_1_per_img)

        split_data[2]['segmentation'].append(seg_2_per_img)
        split_data[2]['scores'].append(score_2_per_img)
        split_data[2]['labels'].append(label_2_per_img)

        split_data[3]['segmentation'].append(seg_3_per_img)
        split_data[3]['scores'].append(score_3_per_img)
        split_data[3]['labels'].append(label_3_per_img)

    return split_data

def plot_one_box(x, img, color=None, label=None, score=None, line_thickness=None, mask=None):
    tl = 1
    color = color or [random.randint(0, 255) for _ in range(3)]
    c1, c2 = (int(x[0]), int(x[1])), (int(x[2]), int(x[3]))
    cv2.rectangle(img, c1, c2, color, thickness=tl)
    if label:
        tf = max(tl - 1, 1)  # font thickness
        t_size = cv2.getTextSize(label, 0, fontScale=tl / 3, thickness=tf)[0]
        c2 = c1[0] + t_size[0], c1[1] - t_size[1] - 3
        cv2.rectangle(img, c1, c2, color, -1)  # filled
        cv2.putText(img,
                    label, (c1[0], c1[1] - 2),
                    0,
                    tl / 3, [225, 255, 255],
                    thickness=3,
                    lineType=cv2.LINE_AA)
        if score is not None:
            cv2.putText(img, score, (c1[0], c1[1] + 30), 0, tl / 3, [225, 255, 255], thickness=tf, lineType=cv2.LINE_AA)
    # print("c1c2 = {} {}".format(c1, c2))
    if mask is not None:
        v = Visualizer(img, scale=1)
        vis_mask = v.draw_binary_mask(mask[0].cpu().numpy(), color=None, edge_color=None, text=None)
        img = vis_mask.get_image()
    return img


def draw_bboxes(ori_img, bbox, mask=None, offset=(0, 0), cvt_color=False):
    img = ori_img
    for i, box in enumerate(bbox):
        if mask is not None and mask.shape[0] > 0:
            m = mask[i]
        else:
            m = None
        x1, y1, x2, y2 = [int(i) for i in box[:4]]
        x1 += offset[0]
        x2 += offset[0]
        y1 += offset[1]
        y2 += offset[1]
        if len(box) > 4:
            score = '{:.2f}'.format(box[4])
            label = int(box[5])
        else:
            score = None
            label = None
        # box text and bar
        color = COCO_CATEGORIES[label-1]['color']
        class_name = COCO_CATEGORIES[label-1]['name']
        label_str = '{}@{}'.format(class_name, score)
        # t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_PLAIN, 2 , 2)[0]
        # img = plot_one_box([x1, y1, x2, y2], img, color, label, score=score, mask=m)
        # img = plot_one_box([x1, y1, x2, y2], img, color, label_str, score=None, mask=m)
        img = plot_one_box([x1, y1, x2, y2], img, color, None, score=None, mask=m)
    return img


def draw_points(img: np.ndarray, points: np.ndarray, color=(255, 255, 255)) -> np.ndarray:
    assert len(points.shape) == 2 and points.shape[1] == 2, 'invalid points shape: {}'.format(points.shape)
    for i, (x, y) in enumerate(points):
        if i >= 300:
            color = (0, 255, 0)
        cv2.circle(img, (int(x), int(y)), 2, color=color, thickness=2)
    return img


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()

# def save_viz(image, polys, save_path, filename):
#     colormap = mpl.cm.Paired.colors
#     colormap = (
#         (0.6509803921568628, 0.807843137254902, 0.8901960784313725),
#         (0.12156862745098039, 0.47058823529411764, 0.7058823529411765),
#         (0.984313725490196, 0.6039215686274509, 0.6),
#         (0.8901960784313725, 0.10196078431372549, 0.10980392156862745),
#         (0.9921568627450981, 0.7490196078431373, 0.43529411764705883),
#         (1.0, 0.4980392156862745, 0.0),
#         (0.792156862745098, 0.6980392156862745, 0.8392156862745098),
#         (0.41568627450980394, 0.23921568627450981, 0.6039215686274509),
#         (1.0, 1.0, 0.6),
#         (0.6941176470588235, 0.34901960784313724, 0.1568627450980392))
#
#     num_color = len(colormap)
#
#     plt.axis('off')
#     plt.imshow(image)
#
#     for i, polygon in enumerate(polys):
#         color = colormap[i % num_color]
#         plt.gca().add_patch(Patches.Polygon(polygon, fill=False, ec=color, linewidth=1.5))
#         plt.plot(polygon[:,0], polygon[:,1], color=color, marker='.')
#
#     impath = osp.join(save_path, 'viz')
#     if not osp.exists(impath):
#         os.makedirs(impath)
#     impath = osp.join(impath, filename)
#     plt.savefig(impath, bbox_inches='tight', pad_inches=0.0)
#     plt.clf()

def save_viz_ref(image, ins_coord, geo_coord, save_path, filename):
    colormap = {'polygon': (0.518, 0.922, 1.0),
                'polyline': (0.929, 0.678, 0.737),
                'line_segment': (0.984, 0.529, 0.220),
                'point': (1.0, 0.862, 0.137)}

    for l, ins_res in enumerate(ins_coord):
        plt.axis('off')
        plt.imshow(image)
        # viz ins
        polygon = ins_res[0]
        color = colormap['polygon']

        plt.plot(polygon[:, 0], polygon[:, 1], color=color, linewidth=0, marker='.', markersize=6, markerfacecolor='gold',
                 markeredgecolor='gold')

        impath = osp.join(save_path, 'ins_viz')
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, filename.split('.')[0] + f'_{l}'+'.jpg')
        plt.savefig(impath, bbox_inches='tight', pad_inches=0.0)
        plt.clf()

    for l, geo_res in enumerate(geo_coord):
        # viz ins
        plt.axis('off')
        plt.imshow(image)
        for polygon in geo_res[0]:
            color = colormap['polygon']
            plt.plot(polygon[:, 0], polygon[:, 1], color=color, linewidth=0, marker='.', markersize=6,
                     markerfacecolor='gold',
                     markeredgecolor='gold')

        impath = osp.join(save_path, 'geo_viz')
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, filename.split('.')[0] + f'_{l}'+'.jpg')
        plt.savefig(impath, bbox_inches='tight', pad_inches=0.0)
        plt.clf()


def save_viz_init_ref(image, geo_coord, geo_gt, save_path, filename, folder_name='viz'):
    colormap = {1: (0.518, 0.922, 1.0),
                2: (0.929, 0.678, 0.737),
                3: (0.984, 0.529, 0.220),
                'point': (0.91, 0.17, 0.31)}

    # 获取图像尺寸（用于绘制边框）
    img_height, img_width = image.shape[:2]

    for l, geo_res in enumerate(geo_coord):
        # 初始化画布并设置背景为白色
        fig = plt.figure(figsize=(img_width/100, img_height/100), dpi=100, facecolor='white')
        ax = plt.gca()
        plt.axis('off')

        # 显示原始图像（若需要透明背景，可设置 alpha=0.5 等）
        # plt.imshow(image)

        # 绘制黑色边框（覆盖图像边缘）
        # border = plt.Rectangle(
        #     (0, 0), img_width, img_height,
        #     linewidth=1, edgecolor='grey', facecolor='none', zorder=10
        # )
        # ax.add_patch(border)

        # 绘制segmentation（开放的polyline）
        for ann in geo_gt:
            if 'segmentation' in ann:
                cat = ann['category_id']
                color = colormap[cat]
                for seg in ann['segmentation']:
                    polygon = np.array(seg).reshape(-1, 2)
                    plt.plot(polygon[:, 0], polygon[:, 1], color=color, linewidth=1)

        # 绘制点并设置透明度
        for polygon in geo_res:
            color = colormap[1]
            plt.plot(
                polygon[:, 0], polygon[:, 1],
                color=color, linewidth=0, marker='.', markersize=4, markeredgewidth=0.5,
                markerfacecolor='gold', markeredgecolor='#aeaeae',
                alpha=0.7  # 透明度设置（0=全透明，1=不透明）
            )

        # 保存图像（调整pad_inches留出边框空间）
        impath = osp.join(save_path, folder_name)
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, filename.split('.')[0] + f'_{l}' + '.jpg')
        plt.savefig(impath, bbox_inches='tight', dpi=600, pad_inches=0.1, facecolor='white')
        plt.close(fig)  # 关闭当前figure以释放内存

def save_viz_ins_ref(image, ins_coord, ins_sampling, ins_attention, geo_gt, save_path, filename, folder_name='viz'):
    colormap = {1: (0.518, 0.922, 1.0),
                2: (0.929, 0.678, 0.737),
                3: (0.984, 0.529, 0.220),
                'point': (0.91, 0.17, 0.31)}

    # 获取图像尺寸（用于绘制边框）
    img_height, img_width = image.shape[:2]

    for l, (ins_res, ins_samp_p, ins_attn_w) in enumerate(zip(ins_coord, ins_sampling, ins_attention)):
        # 初始化画布并设置背景为白色
        fig = plt.figure(figsize=(img_width/100, img_height/100), dpi=100, facecolor='white')
        ax = plt.gca()
        plt.axis('off')

        # 绘制segmentation（开放的polyline）
        for ann in geo_gt:
            if 'segmentation' in ann:
                cat = ann['category_id']
                color = colormap[cat]
                for seg in ann['segmentation']:
                    polygon = np.array(seg).reshape(-1, 2)
                    plt.plot(polygon[:, 0], polygon[:, 1], color=color, linewidth=1)

        # 绘制点并设置透明度
        color = colormap[1]
        plt.plot(
            ins_res[:, 0], ins_res[:, 1],
            color=color, linewidth=0, marker='.', markersize=4, markeredgewidth=0.5,
            markerfacecolor='gold', markeredgecolor='#aeaeae',
            alpha=0.7  # 透明度设置（0=全透明，1=不透明）
        )

        # 绘制采样点（带颜色映射）
        flat_samples = ins_samp_p.reshape(-1, 2)
        flat_weights = ins_attn_w.ravel()

        # norm = Normalize(vmin=np.min(flat_weights), vmax=np.max(flat_weights))
        # vmin = np.quantile(flat_weights, 0.05)
        # vmax = np.quantile(flat_weights, 0.95)
        # norm = Normalize(vmin=vmin, vmax=vmax)

        norm = LogNorm(vmin=np.min(flat_weights) + 1e-6,
                       vmax=np.max(flat_weights))
        scatter = ax.scatter(
            flat_samples[:, 0],
            flat_samples[:, 1],
            c=flat_weights,
            cmap='Purples',  # 使用蓝调色系[4,6](@ref)   # viridis
            norm=norm,
            s=10,
            marker='^',  # 三角形标记采样点
            # edgecolor='#aeaeae',
            linewidth=0.5,
            alpha=0.8,
            zorder=10
        )

        # 保存图像（调整pad_inches留出边框空间）
        impath = osp.join(save_path, folder_name)
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, filename.split('.')[0] + f'_{l}' + '.jpg')
        plt.savefig(impath, bbox_inches='tight', dpi=600, pad_inches=0.0, facecolor='white')
        plt.close(fig)  # 关闭当前figure以释放内存

def save_viz_geo_ref(image, geo_coord, geo_sampling, geo_attention, geo_gt, save_path, filename, folder_name='viz'):
    colormap = {1: (0.518, 0.922, 1.0),
                2: (0.929, 0.678, 0.737),
                3: (0.984, 0.529, 0.220),
                'point': (0.91, 0.17, 0.31)}

    # 获取图像尺寸（用于绘制边框）
    img_height, img_width = image.shape[:2]

    for l, (geo_res, sampling, weight) in enumerate(zip(geo_coord, geo_sampling, geo_attention)):
        # 初始化画布并设置背景为白色
        fig = plt.figure(figsize=(img_width/100, img_height/100), dpi=100, facecolor='white')
        ax = plt.gca()
        plt.axis('off')

        # 绘制segmentation（开放的polyline）
        for ann in geo_gt:
            if 'segmentation' in ann:
                cat = ann['category_id']
                color = colormap[cat]
                for seg in ann['segmentation']:
                    polygon = np.array(seg).reshape(-1, 2)
                    plt.plot(polygon[:, 0], polygon[:, 1], color=color, linewidth=1)

        # 绘制点并设置透明度
        for polygon, p_s, p_w in zip(geo_res, sampling, weight):
            color = colormap[1]
            plt.plot(
                polygon[:, 0], polygon[:, 1],
                color=color, linewidth=0, marker='.', markersize=4, markeredgewidth=0.5,
                markerfacecolor='gold', markeredgecolor='#aeaeae',
                alpha=0.7  # 透明度设置（0=全透明，1=不透明）
            )
            # 绘制采样点（带颜色映射）
            flat_samples = p_s.reshape(-1, 2)
            flat_weights = p_w.ravel()

            norm = LogNorm(vmin=np.min(flat_weights) + 1e-6,
                           vmax=np.max(flat_weights))
            scatter = ax.scatter(
                flat_samples[:, 0],
                flat_samples[:, 1],
                c=flat_weights,
                cmap='Purples',  # 使用蓝调色系[4,6](@ref)   # viridis
                norm=norm,
                s=5,
                marker='+',  # 三角形标记采样点
                # edgecolor='#aeaeae',
                linewidth=0.5,
                alpha=0.8,
                zorder=10
            )

        # 保存图像（调整pad_inches留出边框空间）
        impath = osp.join(save_path, folder_name)
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, filename.split('.')[0] + f'_{l}' + '.jpg')
        plt.savefig(impath, bbox_inches='tight', dpi=600, pad_inches=0.1, facecolor='white')
        plt.close(fig)  # 关闭当前figure以释放内存

def simplify_polygon(poly, thres=10):
    if (poly[0] == poly[-1]).all():
        poly = poly[:-1]
    lines = np.concatenate((poly, np.roll(poly, -1, axis=0)), axis=1)
    vec0 = lines[:, 2:] - lines[:, :2]
    vec1 = np.roll(vec0, -1, axis=0)
    vec0_ang = np.arctan2(vec0[:,1], vec0[:,0]) * 180 / np.pi
    vec1_ang = np.arctan2(vec1[:,1], vec1[:,0]) * 180 / np.pi
    lines_ang = np.abs(vec0_ang - vec1_ang)

    flag1 = np.roll((lines_ang > thres), 1, axis=0)
    flag2 = np.roll((lines_ang < 360 - thres), 1, axis=0)   #
    simple_poly = poly[np.bitwise_and(flag1, flag2)]
    if len(simple_poly) > 1:
        simple_poly = np.concatenate((simple_poly, simple_poly[0].reshape(-1,2)))
    else:
        simple_poly = np.array([[0,0]])
    return simple_poly


def get_valid_polygons(polys_cls, polys_coord, simplify_threshold=-1):
    polys_list = []
    for ri in range(len(polys_cls)):
        fg_mask_per_instance = polys_cls[ri]  # classify valid points
        pred_coord_per_instance = polys_coord[ri]  # all point coords
        valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]  # get valid point coords

        if len(valid_coord_per_instance) > 0:
            points = valid_coord_per_instance.cpu().numpy().astype(np.int32)
            if len(points) >= 4 and Polygon(points).area >= 50:
                points = np.concatenate([points, points[0].reshape(1, 2)])
                if simplify_threshold > 0:
                    points = simplify_polygon(points, thres=simplify_threshold)
                polys_list.append(points)
            else:
               continue
        else:
            continue
    return polys_list


def get_top3_instances(scores, labels, ins_coord, geo_coord, ins_sampling_l, geo_sampling_l, ins_attention_w, geo_attention_w):
    """
    改进版：动态处理实例数量不足3的情况[1](@ref)
    参数：
        scores: shape(1,50) 的得分数组
        labels: shape(1,50) 的标签数组（假设标签为0/1/2）
        coords: shape(1,50,40,2) 的坐标数组
    返回：
        字典：{类别: (top_scores, top_labels, top_coords)}
    """
    # 去除冗余维度（兼容批量输入）
    scores = np.squeeze(scores)
    labels = np.squeeze(labels)
    # coords = np.squeeze(coords)

    result = {}

    for category in [1, 2, 3]:
        mask = labels == category
        indices = np.where(mask)[0]

        # 跳过空类别
        if len(indices) == 0:
            result[category] = ([], [], [])

        # 动态计算截取数量[2](@ref)
        category_scores = scores[indices]
        top_k = min(3, len(indices))  # 新增逻辑
        sorted_idx = np.argsort(-category_scores)[:top_k]

        # 映射原始索引
        top_indices = indices[sorted_idx]

        # 组织返回数据
        result[category] = (
            scores[top_indices],
            labels[top_indices],
            [i[top_indices] for i in ins_coord],
            [i[top_indices] for i in geo_coord],
            [i[top_indices] for i in ins_sampling_l],
            [i[top_indices] for i in geo_sampling_l],
            [i[top_indices] for i in ins_attention_w],
            [i[top_indices] for i in geo_attention_w],
        )


    ins_coord_list, geo_coord_list = [], []
    ins_sampling_l_list, geo_sampling_l_list, ins_attention_w_list, geo_attention_w_list = [], [], [], []
    for i in range(4):
        ins_coord_list_i, geo_coord_list_i = [], []
        ins_sampling_l_list_i, geo_sampling_l_list_i, ins_attention_w_list_i, geo_attention_w_list_i = [], [], [], []
        for c in [1, 2, 3]:
            ins_coord_list_i.append(result[c][2][i])
            geo_coord_list_i.append(result[c][3][i])
            ins_sampling_l_list_i.append(result[c][4][i])
            geo_sampling_l_list_i.append(result[c][5][i])
            ins_attention_w_list_i.append(result[c][6][i])
            geo_attention_w_list_i.append(result[c][7][i])

        top_ins_coord = np.vstack(ins_coord_list_i)
        top_geo_coord = np.vstack(geo_coord_list_i)
        top_ins_sampling_l = np.vstack(ins_sampling_l_list_i)
        top_geo_sampling_l = np.vstack(geo_sampling_l_list_i)
        top_ins_attention_w = np.vstack(ins_attention_w_list_i)
        top_geo_attention_w = np.vstack(geo_attention_w_list_i)

        ins_coord_list.append(top_ins_coord)
        geo_coord_list.append(top_geo_coord)
        ins_sampling_l_list.append(top_ins_sampling_l)
        geo_sampling_l_list.append(top_geo_sampling_l)
        ins_attention_w_list.append(top_ins_attention_w)
        geo_attention_w_list.append(top_geo_attention_w)

    return ins_coord_list, geo_coord_list, ins_sampling_l_list, geo_sampling_l_list, ins_attention_w_list, geo_attention_w_list

class Detector(object):
    def __init__(self, args, model=None, ann=None, postprocessors=None, seq_num=2, img_dir=None):

        self.args = args
        self.detr = model
        self.postprocessors = postprocessors
        self.img_dir = img_dir

        self.file_name = seq_num['file_name']
        self.id = seq_num['id']
        self.img_height = 300   # 800   256
        self.img_width = 300   # 1333   256
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]

        self.save_path = os.path.join(self.args.output_dir, 'results')
        os.makedirs(self.save_path, exist_ok=True)
        self.anns = ann

    def init_img(self, img):
        ori_img = img.copy()
        self.seq_h, self.seq_w = img.shape[:2]
        scale = self.img_height / min(self.seq_h, self.seq_w)
        if max(self.seq_h, self.seq_w) * scale > self.img_width:
            scale = self.img_width / max(self.seq_h, self.seq_w)
        target_h = int(self.seq_h * scale)
        target_w = int(self.seq_w * scale)
        img = cv2.resize(img, (target_w, target_h))
        # img = F.to_tensor(img) / 255
        img = F.normalize(F.to_tensor(img), self.mean, self.std)
        img = img.unsqueeze(0)
        return img, ori_img

    @staticmethod
    def filter_dt_by_score(dt_instances: Instances, prob_threshold: float) -> Instances:
        keep = dt_instances.scores > prob_threshold
        return dt_instances[keep]

    @staticmethod
    def visualize_img_with_bbox(img_path, img, dt_instances: Instances, ref_pts=None, gt_boxes=None):
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if dt_instances.has('scores'):
            if dt_instances.has('masks'):
                img_show = draw_bboxes(img, np.concatenate(
                    [dt_instances.boxes, dt_instances.scores.reshape(-1, 1), dt_instances.labels.reshape(-1, 1)],
                    axis=-1), dt_instances.masks)
            else:
                img_show = draw_bboxes(img, np.concatenate(
                    [dt_instances.boxes, dt_instances.scores.reshape(-1, 1), dt_instances.labels.reshape(-1, 1)],
                    axis=-1))
        else:
            img_show = draw_bboxes(img, dt_instances.boxes)
        if ref_pts is not None:
            img_show = draw_points(img_show, ref_pts)
        cv2.imwrite(img_path, img_show)

    def detect(self, prob_threshold=0.7, vis=True):   # 0.7
        #
        img = cv2.imread(os.path.join(self.img_dir, self.file_name))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        cur_img, ori_img = self.init_img(img)
        outputs, ins_output, geo_output, sampling_l_list, attention_w_list = self.detr(cur_img.cuda().float())

        out_logits = outputs['pred_logits']
        prob = out_logits.sigmoid()   # b, 100, 3
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)

        scores = topk_values
        labels = topk_indexes % out_logits.shape[2]
        scores = scores.cpu().detach().numpy()
        labels = labels.cpu().detach().numpy()

        orig_target_sizes = torch.stack([torch.tensor([self.seq_h, self.seq_w]).cuda()])

        # ins_coord
        img_h, img_w = orig_target_sizes.unbind(1)
        ins_coord = [img_w * i[:, :, :2] for i in ins_output[2:]]
        ins_coord = [i.squeeze().cpu().detach().numpy() for i in ins_coord]
        # geo_coord
        geo_coord = [img_w * i[:, :, :] for i in geo_output[2:]]
        geo_coord = [i.cpu().detach().numpy().reshape(50, 40, 2) for i in geo_coord]
        # sampling location
        ins_index = [x for x in range(50 * (40 + 1)) if x % (40 + 1) == 0]
        kpt_index = [x for x in range(50 * (40 + 1)) if x % (40 + 1) != 0]

        sampling_l = [i.squeeze()[:, 0, 0, :, :]for i in sampling_l_list]
        sampling_l = [i.cpu().detach().numpy() for i in sampling_l]   # 2050, 2, 2
        ins_sampling_l = [np.clip(300 * np.take(i, ins_index, axis=0), 0, 300) for i in sampling_l]
        geo_sampling_l = [np.clip(300 * np.take(i, kpt_index, axis=0).reshape(50, 40, -1, 2), 0, 300) for i in sampling_l]

        # attention weight
        attention_w = [i.squeeze()[:, 0, 0, :] for i in attention_w_list]
        attention_w = [i.cpu().detach().numpy() for i in attention_w]   # 2050, 2
        ins_attention_w = [np.take(i, ins_index, axis=0) for i in attention_w]
        geo_attention_w = [np.take(i, kpt_index, axis=0).reshape(50, 40, -1) for i in attention_w]

        ins_coord_list, geo_coord_list, ins_sampling_l_list, geo_sampling_l_list, ins_attention_w_list, geo_attention_w_list = get_top3_instances(scores, labels, ins_coord, geo_coord, ins_sampling_l, geo_sampling_l, ins_attention_w, geo_attention_w)

        save_viz_ins_ref(img, ins_coord_list, ins_sampling_l_list, ins_attention_w_list, self.anns, self.save_path, filename=self.file_name, folder_name='viz_iter_ins_ref')
        save_viz_geo_ref(img, geo_coord_list, geo_sampling_l_list, geo_attention_w_list, self.anns, self.save_path, filename=self.file_name, folder_name='viz_iter_geo_ref')




if __name__ == '__main__':
    from main_uvm_multi_vector import get_args_parser  ###
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    cfg = Config.fromfile(args.config_file)
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)
    for k,v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        else:
            raise ValueError("Key {} can used by args only".format(k))

    # load model and weights
    from models.registry import MODULE_BUILD_FUNCS
    assert args.modelname in MODULE_BUILD_FUNCS._module_dict
    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, _, postprocessors = build_func(args)

    args.resume = args.resume or 'weights/multi_vector_r50.pth'
    args.eval = True

    checkpoint = torch.load(args.resume, map_location='cpu')
    model = load_model(model, args.resume)
    model.eval()
    detr = model.cuda()

    ann_path = './data/multi_vector/annotations/val.json'
    img_dir = './data/multi_vector/val'

    coco = COCO(ann_path)

    annos = json.load(open(ann_path, 'r'))
    images = annos['images']   #[1000:2000]

    for seq_num in tqdm(images):
        anno_ids = coco.getAnnIds(imgIds=seq_num['id'])
        ann_per_img = coco.loadAnns(anno_ids)
        det = Detector(args, model=detr, ann=ann_per_img, postprocessors=postprocessors, seq_num=seq_num, img_dir=img_dir)
        det.detect(vis=True)
