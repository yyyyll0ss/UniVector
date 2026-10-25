import copy
import os
import math
from typing import List
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms
from torch import Tensor
from pycocotools.coco import COCO
from util import box_ops
from util.poly_ops import nms_polygons, nms_polygons_valid, filter_by_score, polygon_iou_nms

from util.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)
import numpy as np
from shapely.geometry import Polygon
from datasets.coco_crowdai import convert_coco_polygon_to_mask
from datasets.coco_challenge import convert_coco_polys_to_mask
from PIL import Image, ImageDraw


def nms_corner(poly, scores, thres):
    """
    Perform Non-Maximum Suppression (NMS) on polygon vertices to remove redundant vertices.

    :param poly: np.ndarray, shape (N, 2), the coordinates of polygon vertices.
                 N is the number of vertices.
    :param scores: np.ndarray, shape (N,), the classification scores of each vertex.
    :param thres: float, the distance threshold for suppressing vertices.
    :return: np.ndarray, indices of the vertices to keep after NMS.
    """
    # Sort vertices by their scores in descending order
    index = np.argsort(scores)[::-1]  # Indices of vertices sorted by score
    keep = []  # Indices of vertices to keep

    while index.shape[0] > 0:
        # Select the vertex with the highest score
        i = index[0]
        keep.append(i)

        # Calculate distances between the selected vertex and the remaining vertices
        dx = poly[i, 0] - poly[index[1:], 0]
        dy = poly[i, 1] - poly[index[1:], 1]
        d = np.sqrt(dx ** 2 + dy ** 2)  # Euclidean distance

        # Keep vertices that are farther than the threshold
        idx = np.where(d > thres)[0]

        # Update index to exclude suppressed vertices
        index = index[idx + 1]

    # Sort the kept indices for consistent ordering
    keep = np.sort(keep)
    refined_poly = poly[keep]
    return refined_poly

def vec2mask(vectors, img_h, img_w):
    mask = np.zeros((img_h, img_w), dtype=np.uint8)
    vectors = [np.array(v) for v in vectors]

    # 将 numpy 数组转为 Pillow 图像对象
    img = Image.fromarray(mask.astype(np.uint8))

    draw = ImageDraw.Draw(img)

    # 绘制多边形
    for vector in vectors:
        vector = [tuple(pt) for pt in vector]  # 转换为元组
        draw.line(vector, fill=1)

    # 将 Pillow 图像转回 numpy 数组
    mask = 255 * np.array(img)
    return mask

def draw_polygon_with_pillow(polygons, graph, set_value=1):
    # 将 numpy 数组转为 Pillow 图像对象
    img = Image.fromarray(graph.astype(np.uint8))

    draw = ImageDraw.Draw(img)

    # 绘制多边形
    for poly in polygons:
        poly = [tuple(pt) for pt in poly]  # 转换为元组
        draw.line(poly, fill=set_value)

    # 将 Pillow 图像转回 numpy 数组
    graph = np.array(img)
    return graph

def douglas_peucker(poly, epsilon):
    """
    递归实现道格拉斯-普克算法的多边形简化。
    参数:
        poly: 原始多边形的顶点坐标列表，例如 [[x1, y1], [x2, y2], ...]
        epsilon: 简化阈值
    返回:
        简化后的多边形顶点坐标列表
    """
    # 若多边形顶点数少于3，则无需简化
    if len(poly) < 3:
        return poly

    # 计算每个点到首尾连线的距离，找出最大距离点
    start, end = poly[0], poly[-1]
    d_max = 0
    index = 0
    for i in range(1, len(poly) - 1):
        point = poly[i]
        d = point_line_distance(point, start, end)
        if d > d_max:
            index = i
            d_max = d

    # 如果最大距离大于阈值epsilon，则递归分解
    if d_max > epsilon:
        # 分成两部分分别递归调用
        left_rec = douglas_peucker(poly[:index + 1], epsilon)
        right_rec = douglas_peucker(poly[index:], epsilon)

        # 合并结果，去掉重复点
        return np.vstack((left_rec[:-1], right_rec))
    else:
        # 否则只保留首尾两点
        return np.array([start, end])

def point_line_distance(point, start, end):
    """
    计算点到线段的距离。
    参数:
        point: 点坐标 [x, y]
        start, end: 线段的起点和终点坐标 [x, y]
    返回:
        点到线段的距离
    """
    if np.all(start == end):
        return np.linalg.norm(point - start)
    else:
        line_vec = end - start
        point_vec = point - start
        line_len = np.dot(line_vec, line_vec)
        proj = np.dot(point_vec, line_vec) / line_len
        proj = np.clip(proj, 0, 1)
        closest = start + proj * line_vec
        return np.linalg.norm(point - closest)

def simplify_polygon_DP(poly, thres=4):
    """
    基于道格拉斯-普克算法的多边形简化函数。
    参数:
        poly: 多边形顶点坐标列表，例如 [[x1, y1], [x2, y2], ...]
        thres: 简化阈值
    返回:
        简化后的多边形顶点坐标列表
    """
    # 如果多边形是闭合的，去除最后一个重复的点
    if (poly[0] == poly[-1]).all():
        poly = poly[:-1]

    # 使用道格拉斯-普克算法简化多边形
    simplified_poly = douglas_peucker(np.array(poly), thres)
    # print(len(np.array(poly)), len(simplified_poly))
    # 如果简化后的多边形多于1个顶点，则闭合多边形
    if len(simplified_poly) > 1:
        simplified_poly = np.vstack((simplified_poly, simplified_poly[0]))

    return simplified_poly

def simplify_polyline_DP(poly, thres=4):
    """
    基于道格拉斯-普克算法的多边形简化函数。
    参数:
        poly: 多边形顶点坐标列表，例如 [[x1, y1], [x2, y2], ...]
        thres: 简化阈值
    返回:
        简化后的多边形顶点坐标列表
    """
    # 如果多边形是闭合的，去除最后一个重复的点
    if (poly[0] == poly[-1]).all():
        poly = poly[:-1]

    # 使用道格拉斯-普克算法简化多边形
    simplified_poly = douglas_peucker(np.array(poly), thres)
    # print(len(np.array(poly)), len(simplified_poly))
    # 如果简化后的多边形多于1个顶点，则闭合多边形
    # if len(simplified_poly) > 1:
    #     simplified_poly = np.vstack((simplified_poly, simplified_poly[0]))

    return simplified_poly


def simplify_polygon_angle(poly, thres=10):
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
        simple_poly = np.array([[0, 0]])
    return simple_poly

def vector_angle_simplify(poly, thres=10, type=1):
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

    if type == 1:
        if len(simple_poly) > 1:
            simple_poly = np.concatenate((simple_poly, simple_poly[0].reshape(-1,2)))
        else:
            simple_poly = np.array([[0, 0]])
    return simple_poly

def box_iou(boxes1, boxes2):
    n = boxes1.size(0)
    boxes1 = boxes1.unsqueeze(0).expand(n, n, 4)
    boxes2 = boxes2.unsqueeze(1).expand(n, n, 4)
    left = torch.cat([boxes1[:, :, :2].unsqueeze(3), boxes2[:, :, :2].unsqueeze(3)], dim=3)
    left = torch.max(left, dim=3)[0]
    right = torch.cat([boxes1[:, :, 2:].unsqueeze(3), boxes2[:, :, 2:].unsqueeze(3)], dim=3)
    right = torch.min(right, dim=3)[0]
    wh = right - left
    wh = torch.clamp(wh, 0, 64000000)
    inter_area = wh[:, :, 0] * wh[:, :, 1]
    boxes1_wh = boxes1[:, :, 2:] - boxes1[:, :, :2]
    boxes1_area = boxes1_wh[:, :, 0] * boxes1_wh[:, :, 1]
    boxes2_wh = boxes2[:, :, 2:] - boxes2[:, :, :2]
    boxes2_area = boxes2_wh[:, :, 0] * boxes2_wh[:, :, 1]
    ious = inter_area / (boxes1_area + boxes2_area - inter_area)

    return torch.clamp(ious, 0, 1)

class PostProcess(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=100, nms_iou_threshold=-1,num_body_points=17) -> None:
        super().__init__()
        self.num_select = num_select
        self.nms_iou_threshold = nms_iou_threshold
        self.num_body_points = num_body_points
    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False, test=False):
        num_select = self.num_select
        out_logits, out_bbox, out_keypoints= outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints']
        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2
        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), num_select, dim=1)
        scores = topk_values

        # bbox
        topk_boxes = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        if test:
            assert not not_to_xyxy
            boxes[:,:,2:] = boxes[:,:,2:] - boxes[:,:,:2]
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))

        # from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        # keypoints
        topk_keypoints = topk_indexes // out_logits.shape[2]
        labels = topk_indexes % out_logits.shape[2]
        keypoints = torch.gather(out_keypoints, 1, topk_keypoints.unsqueeze(-1).repeat(1, 1, self.num_body_points*3))

        Z_pred = keypoints[:, :, :(self.num_body_points*2)]
        V_pred = keypoints[:, :, (self.num_body_points*2):]
        img_h, img_w = target_sizes.unbind(1)
        Z_pred = Z_pred * torch.stack([img_w, img_h], dim=1).repeat(1, self.num_body_points)[:, None, :]
        keypoints_res = torch.zeros_like(keypoints)
        keypoints_res[..., 0::3] = Z_pred[..., 0::2]
        keypoints_res[..., 1::3] = Z_pred[..., 1::2]
        keypoints_res[..., 2::3] = V_pred[..., 0::1]


        if self.nms_iou_threshold > 0:
            raise NotImplementedError
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b,s in zip(boxes, scores)]
            # import ipdb; ipdb.set_trace()
            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i]} for s, l, b, i in zip(scores, labels, boxes, item_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'keypoints': k} for s, l, b, k in zip(scores, labels, boxes, keypoints_res)]

        return results


class PostProcess_v2(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.1   # 0.1
        self.nms_iou_threshold = -1   # 0.1   # bbox nms threshold
        self.nms_dis_threshold = -1   # 2   # point nms threshold
        self.simplify_threshold = -1   # 10   # 30
        # self.DP_threshold = -1   # DP
        self.score_t = 0   # 0.8


    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 100, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)   ###
        pt_scores = torch.sigmoid(pt_cls)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        masks = []
        ###
        batch_valid_vectors = []   #
        batch_valid_scores = []   #
        batch_valid_labels = []   #

        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pt_scores_per_img = pt_scores[bi]   #
            pred_coord_per_img = pt_coord[bi]
            scores_per_img = scores[bi]   #
            labels_per_img = labels[bi]   #

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []
            outputs_mask_per_img = []

            valid_vectors = []
            valid_scores = []   #
            valid_labels = []   #

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # classify valid points
                pt_scores_per_instance = pt_scores_per_img[ri]   # point scores
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords
                scores_per_instance = scores_per_img[ri]   #
                labels_per_instance = labels_per_img[ri]   #

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize
                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                valid_pt_scores_per_instance = pt_scores_per_instance[fg_mask_per_instance]   # get valid point scores

                # mask
                if labels_per_instance != 0:
                    if scores_per_instance > self.score_t:
                        if len(valid_coord_per_instance) > 0:
                            points = valid_coord_per_instance.cpu().numpy()   # .astype(np.int32)
                            points_scores = valid_pt_scores_per_instance.cpu().numpy()
                            points = np.concatenate([points, points[0].reshape(1, 2)])
                            if len(points) >= 4 and Polygon(points).area >= 10:   # 20
                                if self.nms_dis_threshold > 0:
                                    points = nms_corner(points, points_scores, self.nms_dis_threshold)
                                if self.simplify_threshold > 0:
                                    while True:
                                        r_points = simplify_polygon_angle(points, self.simplify_threshold)
                                        if r_points.shape[0] == points.shape[0]:
                                            break
                                        points = r_points
                                # if self.DP_threshold > 0:
                                #     points = simplify_polygon_DP(points, thres=self.DP_threshold)
                                if len(points) >= 4 and Polygon(points).area >= 10:   # 20
                                    mask_per_instance = convert_coco_polygon_to_mask([[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                                    valid_vectors.append(points)
                                    valid_scores.append(scores_per_instance)
                                    valid_labels.append(labels_per_instance)

                                else:
                                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)

                            else:
                                mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                outputs_mask_per_img.append(mask_per_instance)
                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                else:
                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                    outputs_mask_per_img.append(mask_per_instance)
                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)

            #
            batch_valid_vectors.append(valid_vectors)
            batch_valid_scores.append(valid_scores)
            batch_valid_labels.append(valid_labels)


        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]
            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'masks': m[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, masks, polys_cls, polys_coord, item_indices)]

            valid_indices = [nms_polygons_valid(b, s, iou_threshold=self.nms_iou_threshold) for b, s in
                             zip(batch_valid_vectors, batch_valid_scores)]
            res_valid_scores = [[s[idx] for idx in i] for s, i in zip(batch_valid_scores, valid_indices)]
            res_valid_vectors = [[v[idx] for idx in i] for v, i in zip(batch_valid_vectors, valid_indices)]

        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'masks': m, 'polys_cls': p_cls, 'polys_coord': p_coord} for s, l, b, m, p_cls, p_coord in zip(scores, labels, boxes, masks, polys_cls, polys_coord)]

            res_valid_scores, res_valid_vectors = batch_valid_scores, batch_valid_vectors

        return results, res_valid_scores, res_valid_vectors

class PostProcess_v2_stru3d(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.5   # 0.01
        self.nms_iou_threshold = 0.1  # 0.1
        self.DP_threshold = 4  # 4
        # self.score_t = 0.9
        self.angle_threshold = -1   # 30
        # stru3d: 0.5, 0.1 30

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)

        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        # pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        masks = []
        batch_valid_vectors = []   #
        batch_valid_scores = []   #
        # valid_scores = []
        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pred_coord_per_img = pt_coord[bi]
            scores_per_img = scores[bi]   #

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []
            outputs_mask_per_img = []
            valid_vectors = []   #
            valid_scores = []   #

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # classify valid points
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords
                scores_per_instance = scores_per_img[ri]   # scores

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize
                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                # mask
                if len(valid_coord_per_instance) > 0:
                    points = valid_coord_per_instance.cpu().numpy()   # .astype(np.int32)
                    points = np.concatenate([points, points[0].reshape(1, 2)])
                    if self.angle_threshold > 0:
                        points = simplify_polygon_angle(points, thres=self.angle_threshold)
                    if len(points) >= 4 and Polygon(points).area >= 100:   # 100
                        if self.DP_threshold > 0:
                            points = simplify_polygon_DP(points, thres=self.DP_threshold)
                        if len(points) >= 4 and Polygon(points).area >= 100:   # 100
                            mask_per_instance = convert_coco_polygon_to_mask([[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                            valid_vectors.append(points)   #
                            valid_scores.append(scores_per_instance)

                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)

                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)

                else:
                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                    outputs_mask_per_img.append(mask_per_instance)

                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)
            batch_valid_vectors.append(valid_vectors)   #
            batch_valid_scores.append(valid_scores)   #

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'masks': m[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, masks, polys_cls, polys_coord, item_indices)]

            # res_valid_vectors, res_valid_scores = filter_by_score(batch_valid_vectors, batch_valid_scores, score_threshold=self.score_t)
            valid_indices = [polygon_iou_nms(b) for b in batch_valid_vectors]
            # valid_indices = [nms_polygons_valid(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(batch_valid_vectors, batch_valid_scores)]
            res_valid_scores = [[s[idx] for idx in i] for s, i in zip(batch_valid_scores, valid_indices)]
            res_valid_vectors = [[v[idx] for idx in i] for v, i in zip(batch_valid_vectors, valid_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'masks': m, 'polys_cls': p_cls, 'polys_coord': p_coord} for s, l, b, m, p_cls, p_coord in zip(scores, labels, boxes, masks, polys_cls, polys_coord)]
            # res_valid_vectors, res_valid_scores = filter_by_score(batch_valid_vectors, batch_valid_scores, score_threshold=self.score_t)
            res_valid_scores, res_valid_vectors = batch_valid_scores, batch_valid_vectors

        return results, res_valid_scores, res_valid_vectors

class PostProcess_v2_scenecad(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.1   # 0.1
        self.nms_iou_threshold = -1   # 0.1
        self.simplify_threshold = -1   # 30


    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)
        # topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), 100, dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        # pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        masks = []

        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pred_coord_per_img = pt_coord[bi]

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []
            outputs_mask_per_img = []

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # classify valid points
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize
                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                # mask
                if len(valid_coord_per_instance) > 0:
                    points = valid_coord_per_instance.cpu().numpy()   # .astype(np.int32)
                    points = np.concatenate([points, points[0].reshape(1, 2)])
                    if len(points) >= 4 and Polygon(points).area >= 20:
                        if self.simplify_threshold > 0:
                            points = simplify_polygon(points, thres=self.simplify_threshold)
                        if len(points) >= 4 and Polygon(points).area >= 20:
                            mask_per_instance = convert_coco_polygon_to_mask(
                                [[points.astype(float).flatten().tolist()]],
                                int(img_h[bi]),
                                int(img_w[bi]),
                            )
                            outputs_mask_per_img.append(mask_per_instance)

                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)

                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                else:
                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                    outputs_mask_per_img.append(mask_per_instance)

                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)


        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]
            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'masks': m[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, masks, polys_cls, polys_coord, item_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'masks': m, 'polys_cls': p_cls, 'polys_coord': p_coord} for s, l, b, m, p_cls, p_coord in zip(scores, labels, boxes, masks, polys_cls, polys_coord)]


        return results

class PostProcess_v2_topo_boundary(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.01   # 0.1
        self.nms_iou_threshold = -1  # 0.1
        self.DP_threshold = 3  # 1
        self.score_t = 0.7   # 0.5

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)

        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        # pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        batch_valid_masks = []   #
        batch_valid_vectors = []   #
        batch_valid_scores = []   #

        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pred_coord_per_img = pt_coord[bi]
            scores_per_img = scores[bi]   #

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []

            valid_vectors = []   #
            valid_scores = []   #

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # classify valid points
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords
                scores_per_instance = scores_per_img[ri]   # scores

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize
                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                # mask
                if len(valid_coord_per_instance) > 0:
                    points = valid_coord_per_instance.cpu().numpy()   # .astype(np.int32)
                    if len(points) >= 2:
                        if self.DP_threshold > 0:
                            points = simplify_polyline_DP(points, thres=self.DP_threshold)
                        if len(points) >= 2:
                            # mask_per_instance = convert_coco_poly_to_mask([[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                            if scores_per_instance > self.score_t:
                                valid_vectors.append(points)
                                valid_scores.append(scores_per_instance)

                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            # convert_vectors_to_mask
            valid_mask = vec2mask(valid_vectors, int(img_h[bi]), int(img_w[bi]))

            # outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            # masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)
            batch_valid_vectors.append(valid_vectors)   #
            batch_valid_scores.append(valid_scores)   #
            batch_valid_masks.append(valid_mask)

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, polys_cls, polys_coord, item_indices)]

            # if self.score_t > 0:
            #     res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)

            valid_indices = [nms_polygons_valid(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(batch_valid_vectors, batch_valid_scores)]
            res_valid_scores = [[s[idx] for idx in i] for s, i in zip(batch_valid_scores, valid_indices)]
            res_valid_vectors = [[v[idx] for idx in i] for v, i in zip(batch_valid_vectors, valid_indices)]
            res_valid_masks = [[m[idx] for idx in i] for m, i in zip(batch_valid_masks, valid_indices)]
        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'polys_cls': p_cls, 'polys_coord': p_coord} for s, l, b, p_cls, p_coord in zip(scores, labels, boxes, polys_cls, polys_coord)]
            # if self.score_t > 0:
            #    res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)
            res_valid_scores, res_valid_vectors, res_valid_masks = batch_valid_scores, batch_valid_vectors, batch_valid_masks

        return results, res_valid_scores, res_valid_vectors, res_valid_masks

class PostProcess_v2_wireframe(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, num_select=100, nms_iou_threshold=-1) -> None:
        super().__init__()
        self.num_select = num_select
        self.nms_iou_threshold = nms_iou_threshold
        self.score_t = 0.
    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """

        out_logits, out_line, out_pt_coord = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints']

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()
        scores, labels = prob[..., :].max(-1)

        # convert to [x0, y0, x1, y1] format
        img_h, img_w = target_sizes.unbind(1)

        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        lines = out_line * scale_fct[:, None, :]
        # lines = out_pt_coord * scale_fct[:, None, :]

        pt_coord = out_pt_coord * scale_fct[:, None, :]

        if self.score_t > 0:
            filtered_vectors, filtered_scores, filtered_lines, filtered_labels = [], [], [], []
            for vectors_i, scores_i, lines_i, labels_i in zip(pt_coord, scores, lines, labels):
                filtered = [(v, s, l, la) for v, s, l, la in zip(vectors_i, scores_i, lines_i, labels_i) if s > self.score_t]
                filtered_vectors.append([v for v, _, _, _ in filtered])
                filtered_scores.append([s for _, s, _, _ in filtered])
                filtered_lines.append([l for _, _, l, _ in filtered])
                filtered_labels.append([la for _, _, _, la in filtered])

            results = [{'scores': torch.stack(s), 'labels': torch.stack(l), 'lines': torch.stack(b), 'pt_coord': torch.stack(p)} for s, l, b, p in zip(filtered_scores, filtered_labels, filtered_lines, filtered_vectors)]

        else:
            results = [{'scores': s, 'labels': l, 'lines': b, 'pt_coord': p} for s, l, b, p in
                       zip(scores, labels, lines, pt_coord)]

        return results

class PostProcess_v2_challenge(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.01   # 0.1
        self.nms_iou_threshold = -1  # 0.1
        self.DP_threshold = -1  # 4
        self.score_t = 0.3   # 0.5

    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()   # b, 100, 3
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)

        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        # boxes = out_bbox
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        # pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        # top-k
        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        masks = []
        # valid
        batch_valid_vectors = []   #
        batch_valid_scores = []   #
        batch_valid_labels = []   #

        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pred_coord_per_img = pt_coord[bi]
            scores_per_img = scores[bi]   #
            labels_per_img = labels[bi]   #

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []
            outputs_mask_per_img = []

            valid_vectors = []   #
            valid_scores = []   #
            valid_labels = []   #

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # classify valid points
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords
                scores_per_instance = scores_per_img[ri]   # scores
                labels_per_instance = labels_per_img[ri]   # labels

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize

                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                # mask
                if labels_per_instance != 0:
                    if scores_per_instance > self.score_t:
                        if len(valid_coord_per_instance) > 0:
                            points = valid_coord_per_instance.cpu().numpy()   # .astype(np.int32)
                            # shape prior
                            # label_i = labels[b][ri]
                            if labels_per_instance == 1:   # building (polygon)
                                points = np.concatenate([points, points[0].reshape(1, 2)])
                            # if label_i == 2:   # road (polyline)
                            #     points = points
                            if len(points) >= 2:
                                if self.DP_threshold > 0:
                                    points = simplify_polygon_DP(points, thres=self.DP_threshold)
                                if len(points) >= 2:
                                    mask_per_instance = convert_coco_polys_to_mask([[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                                    valid_vectors.append(points)
                                    valid_scores.append(scores_per_instance)
                                    valid_labels.append(labels_per_instance)
                                else:
                                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                            else:
                                mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                outputs_mask_per_img.append(mask_per_instance)
                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                else:
                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                    outputs_mask_per_img.append(mask_per_instance)

                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            # all res per img
            outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)

            # convert_vectors_to_mask
            batch_valid_vectors.append(valid_vectors)   #
            batch_valid_scores.append(valid_scores)   #
            batch_valid_labels.append(valid_labels)

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'masks': m[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, masks, polys_cls, polys_coord, item_indices)]

            # if self.score_t > 0:
            #     res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)

            valid_indices = [nms_polygons_valid(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(batch_valid_vectors, batch_valid_scores)]
            res_valid_scores = [[s[idx] for idx in i] for s, i in zip(batch_valid_scores, valid_indices)]
            res_valid_vectors = [[v[idx] for idx in i] for v, i in zip(batch_valid_vectors, valid_indices)]
            res_valid_labels = [[l[idx] for idx in i] for l, i in zip(batch_valid_labels, valid_indices)]

        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'masks': m, 'polys_cls': p_cls, 'polys_coord': p_coord}
                       for s, l, b, m, p_cls, p_coord in zip(scores, labels, boxes, masks, polys_cls, polys_coord)]

            # if self.score_t > 0:
            #    res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)

            res_valid_scores, res_valid_vectors, res_valid_labels = batch_valid_scores, batch_valid_vectors, batch_valid_labels

        return results, res_valid_scores, res_valid_vectors, res_valid_labels

class PostProcess_v2_multi_vector(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""
    def __init__(self, gt_poly_len=40):
        super().__init__()
        self.gt_poly_len = gt_poly_len
        self.valid_pt_threshold = 0.01   # 0.1
        self.nms_iou_threshold = -1  # 0.1
        self.nms_dis_threshold = -1   # 2
        self.angle_simplify_threshold = -1   # {'building': 30, 'road_boundary': 45, 'center line': 45}
        self.DP_threshold = 2   # 2   # 4
        self.score_t = {'building': 0.1, 'road_boundary': 0.5, 'center_line': 0.5}


    @torch.no_grad()
    def forward(self, outputs, target_sizes):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        out_logits, out_bbox, out_pt_coord, out_pt_cls = outputs['pred_logits'], outputs['pred_boxes'], outputs['pred_keypoints'], outputs['pred_pt_cls']   # outputs['pred_pt_refined'][-1]

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = out_logits.sigmoid()   # b, 100, 3
        k = min(out_logits.shape[1], 100)
        topk_values, topk_indexes = torch.topk(prob.view(out_logits.shape[0], -1), k, dim=1)

        scores = topk_values
        topk_boxes = topk_indexes // out_logits.shape[2]   # (B, 100) // (2) : (B, 100)
        labels = topk_indexes % out_logits.shape[2]
        boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)
        # boxes = out_bbox
        boxes = torch.gather(boxes, 1, topk_boxes.unsqueeze(-1).repeat(1,1,4))   ### (12, 300, 4), 1, (12, 100, 4)

        # out_pt_coord = out_pt_coord.flatten(2, 3)
        pt_coord = torch.gather(out_pt_coord, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 2*self.gt_poly_len))
        pt_coord = pt_coord.reshape(pt_coord.shape[0], pt_coord.shape[1], self.gt_poly_len, 2)
        pt_cls = torch.gather(out_pt_cls, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, self.gt_poly_len))
        # pt_cls = torch.ones(pt_coord.shape[:-1], device=pt_coord.device)
        pt_scores = torch.sigmoid(pt_cls)
        fg_mask = torch.sigmoid(pt_cls) > self.valid_pt_threshold  # 0.1

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]


        # top-k
        b, r, _ = fg_mask.shape
        polys_coord = []
        polys_cls = []
        masks = []
        # valid
        batch_valid_vectors = []   #
        batch_valid_scores = []   #
        batch_valid_labels = []   #

        for bi in range(b):
            fg_mask_per_img = fg_mask[bi]
            pt_scores_per_img = pt_scores[bi]
            pred_coord_per_img = pt_coord[bi]
            scores_per_img = scores[bi]   #
            labels_per_img = labels[bi]   #

            outputs_vector_coord_per_img = []
            outputs_vector_cls_per_img = []
            outputs_mask_per_img = []

            valid_vectors = []   #
            valid_scores = []   #
            valid_labels = []   #

            for ri in range(r):
                fg_mask_per_instance = fg_mask_per_img[ri]   # fg_mask
                pt_scores_per_instance = pt_scores_per_img[ri]   # point score
                pred_coord_per_instance = pred_coord_per_img[ri]   # all point coords
                scores_per_instance = scores_per_img[ri]   # scores
                labels_per_instance = labels_per_img[ri]   # labels

                pred_coord_per_instance[:, 0] = img_w[bi] * pred_coord_per_instance[:, 0]   # resize
                pred_coord_per_instance[:, 1] = img_h[bi] * pred_coord_per_instance[:, 1]   # resize

                valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]   # get valid point coords
                valid_pt_scores_per_instance = pt_scores_per_instance[fg_mask_per_instance]   # get valid point scores
                # mask
                # todo process buidling
                if labels_per_instance == 1:
                    if scores_per_instance > self.score_t['building']:
                        if len(valid_coord_per_instance) > 0:
                            points = valid_coord_per_instance.cpu().numpy()  # .astype(np.int32)
                            points_scores = valid_pt_scores_per_instance.cpu().numpy()
                            # shape prior
                            points = np.concatenate([points, points[0].reshape(1, 2)])

                            if len(points) >= 4 and Polygon(points).area >= 10:
                                if self.DP_threshold > 0:
                                    points = simplify_polygon_DP(points, thres=self.DP_threshold)
                                if self.nms_dis_threshold > 0:
                                    points = nms_corner(points, points_scores, self.nms_dis_threshold)
                                if self.angle_simplify_threshold > 0:
                                    while True:
                                        r_points = vector_angle_simplify(points, self.angle_simplify_threshold, type=labels_per_instance)
                                        if r_points.shape[0] == points.shape[0]:
                                            break
                                        points = r_points
                                if len(points) >= 4 and Polygon(points).area >= 10:
                                    mask_per_instance = convert_coco_polys_to_mask(
                                        [[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                                    valid_vectors.append(points)
                                    valid_scores.append(scores_per_instance)
                                    valid_labels.append(labels_per_instance)
                                else:
                                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                            else:
                                mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                outputs_mask_per_img.append(mask_per_instance)
                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                # todo process road boundary
                elif labels_per_instance == 2:
                    if scores_per_instance > self.score_t['road_boundary']:
                        if len(valid_coord_per_instance) > 0:
                            points = valid_coord_per_instance.cpu().numpy()  # .astype(np.int32)
                            points_scores = valid_pt_scores_per_instance.cpu().numpy()
                            # shape prior
                            # points = np.concatenate([points, points[0].reshape(1, 2)])

                            if len(points) >= 2:
                                if self.DP_threshold > 0:
                                    points = simplify_polyline_DP(points, thres=self.DP_threshold)
                                if self.nms_dis_threshold > 0:
                                    points = nms_corner(points, points_scores, self.nms_dis_threshold)
                                if self.angle_simplify_threshold > 0:
                                    while True:
                                        r_points = vector_angle_simplify(points, self.angle_simplify_threshold,
                                                                         type=labels_per_instance)
                                        if r_points.shape[0] == points.shape[0]:
                                            break
                                        points = r_points
                                if len(points) >= 2:
                                    mask_per_instance = convert_coco_polys_to_mask(
                                        [[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                                    valid_vectors.append(points)
                                    valid_scores.append(scores_per_instance)
                                    valid_labels.append(labels_per_instance)
                                else:
                                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                            else:
                                mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                outputs_mask_per_img.append(mask_per_instance)
                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                # todo process center line
                elif labels_per_instance == 3:
                    if scores_per_instance > self.score_t['center_line']:
                        if len(valid_coord_per_instance) > 0:
                            points = valid_coord_per_instance.cpu().numpy()  # .astype(np.int32)
                            points_scores = valid_pt_scores_per_instance.cpu().numpy()
                            # shape prior
                            # points = np.concatenate([points, points[0].reshape(1, 2)])

                            if len(points) >= 2:
                                if self.DP_threshold > 0:
                                    points = simplify_polyline_DP(points, thres=self.DP_threshold)
                                if self.nms_dis_threshold > 0:
                                    points = nms_corner(points, points_scores, self.nms_dis_threshold)
                                if self.angle_simplify_threshold > 0:
                                    while True:
                                        r_points = vector_angle_simplify(points, self.angle_simplify_threshold,
                                                                         type=labels_per_instance)
                                        if r_points.shape[0] == points.shape[0]:
                                            break
                                        points = r_points
                                if len(points) >= 2:
                                    mask_per_instance = convert_coco_polys_to_mask(
                                        [[points.astype(np.float).flatten().tolist()]], img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                                    valid_vectors.append(points)
                                    valid_scores.append(scores_per_instance)
                                    valid_labels.append(labels_per_instance)
                                else:
                                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                    outputs_mask_per_img.append(mask_per_instance)
                            else:
                                mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                                outputs_mask_per_img.append(mask_per_instance)
                        else:
                            mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                            outputs_mask_per_img.append(mask_per_instance)
                    else:
                        mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                        outputs_mask_per_img.append(mask_per_instance)
                else:
                    mask_per_instance = torch.zeros(1, img_h[bi], img_w[bi])
                    outputs_mask_per_img.append(mask_per_instance)


                # coord/cls
                outputs_vector_coord_per_img.append(pred_coord_per_instance)
                outputs_vector_cls_per_img.append(fg_mask_per_instance)

            # all res per img
            outputs_mask_per_img = torch.cat(outputs_mask_per_img, dim=0).to(out_logits.device).unsqueeze(1).cpu()
            outputs_vector_coord_per_img = torch.stack(outputs_vector_coord_per_img, dim=0).to(out_logits.device).cpu()
            outputs_vector_cls_per_img = torch.stack(outputs_vector_cls_per_img, dim=0).to(out_logits.device).cpu()

            masks.append(outputs_mask_per_img)
            polys_coord.append(outputs_vector_coord_per_img)
            polys_cls.append(outputs_vector_cls_per_img)

            # convert_vectors_to_mask
            batch_valid_vectors.append(valid_vectors)   #
            batch_valid_scores.append(valid_scores)   #
            batch_valid_labels.append(valid_labels)

        if self.nms_iou_threshold > 0:
            item_indices = [nms(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(boxes, scores)]

            results = [{'scores': s[i], 'labels': l[i], 'boxes': b[i], 'masks': m[i], 'polys_cls': p_cls[i], 'polys_coord': p_coord[i]}
                       for s, l, b, m, p_cls, p_coord, i in zip(scores, labels, boxes, masks, polys_cls, polys_coord, item_indices)]

            # if self.score_t > 0:
            #     res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)

            valid_indices = [nms_polygons_valid(b, s, iou_threshold=self.nms_iou_threshold) for b, s in zip(batch_valid_vectors, batch_valid_scores)]
            res_valid_scores = [[s[idx] for idx in i] for s, i in zip(batch_valid_scores, valid_indices)]
            res_valid_vectors = [[v[idx] for idx in i] for v, i in zip(batch_valid_vectors, valid_indices)]
            res_valid_labels = [[l[idx] for idx in i] for l, i in zip(batch_valid_labels, valid_indices)]

        else:
            results = [{'scores': s, 'labels': l, 'boxes': b, 'masks': m, 'polys_cls': p_cls, 'polys_coord': p_coord}
                       for s, l, b, m, p_cls, p_coord in zip(scores, labels, boxes, masks, polys_cls, polys_coord)]

            # if self.score_t > 0:
            #    res_valid_vectors, res_valid_scores, res_valid_masks = filter_by_score(batch_valid_vectors, batch_valid_scores, batch_valid_masks, score_threshold=self.score_t)

            res_valid_scores, res_valid_vectors, res_valid_labels = batch_valid_scores, batch_valid_vectors, batch_valid_labels

        return results, res_valid_scores, res_valid_vectors, res_valid_labels
