"""
Utilities for polygon manipulation.
"""
import torch
import numpy as np
from shapely.geometry import Polygon


def is_clockwise(points):
    """Check whether a sequence of points is clockwise ordered
    """
    # points is a list of 2d points.
    assert len(points) > 0
    s = 0.0
    for p1, p2 in zip(points, points[1:] + [points[0]]):
        s += (p2[0] - p1[0]) * (p2[1] + p1[1])
    return s > 0.0

def resort_corners(corners):
    """Resort a sequence of corners so that the first corner starts
       from upper-left and counterclockwise ordered in image
    """
    corners = np.array(corners).reshape(-1, 2)
    x_y_square_sum = corners[:, 0]**2 + corners[:, 1]**2
    start_corner_idx = np.argmin(x_y_square_sum)

    corners_sorted = np.concatenate([corners[start_corner_idx:], corners[:start_corner_idx]])

    ## sort points clockwise (counterclockwise in image)
    if not is_clockwise(corners_sorted[:,:2].tolist()):
        corners_sorted[1:] = np.flip(corners_sorted[1:], 0)

    return corners_sorted.reshape(-1).tolist()


def ensure_counterclockwise(points):
    """
    检查一个点集是否为逆时针排列，若不是，则调整为逆时针。

    参数:
        points (list): 输入的点列表，格式为 [x1, y1, x2, y2, ...]。

    返回:
        list: 调整后的点列表，确保为逆时针方向。
    """
    # 将线性点列表转换为点对列表
    if len(points) % 2 != 0:
        raise ValueError("点列表长度必须为偶数")

    point_pairs = [(points[i], points[i + 1]) for i in range(0, len(points), 2)]

    # 计算多边形的有向面积
    area = 0
    for i in range(len(point_pairs)):
        x1, y1 = point_pairs[i]
        x2, y2 = point_pairs[(i + 1) % len(point_pairs)]
        area += (x2 - x1) * (y2 + y1)

    # 如果有向面积为正，则点集为逆时针方向；否则反转点集
    if area > 0:
        return points
    else:
        # 反转点集
        reversed_points = []
        for x, y in reversed(point_pairs):
            reversed_points.extend([x, y])
        return reversed_points

def remove_duplicates(coords):
    coords = coords.reshape(-1, 2)
    # 将数组中的坐标转换为元组，并利用 set 去除重复项
    unique_coords = list(map(tuple, coords))
    unique_coords = list(dict.fromkeys(unique_coords))
    # 将唯一的坐标转换回 NumPy 数组并保持原始顺序
    unique_coords_arr = np.array(unique_coords)
    # 如果首尾坐标不一致，则添加首坐标至末尾以确保多边形封闭
    if not np.array_equal(unique_coords_arr[0], unique_coords_arr[-1]):
        unique_coords_arr = np.vstack([unique_coords_arr, unique_coords_arr[0]])
    return unique_coords_arr.reshape(-1)


def remove_duplicate_coordinates(coordinates):
    coordinates = np.array(coordinates).reshape(-1, 2)
    coordinates = coordinates.tolist()

    seen = set()  # 创建一个集合用于存储已经出现过的坐标
    result = []  # 创建一个列表用于存储去重后的坐标

    for coord in coordinates:
        # 将二维坐标转换为元组，因为集合中只能存储不可变对象
        coord_tuple = tuple(coord)

        # 如果该坐标已经在集合中出现过，则跳过
        if coord_tuple in seen:
            continue

        # 否则，将该坐标添加到结果列表中，并将其加入集合中
        result.append(coord)
        seen.add(coord_tuple)

    return np.array(result).reshape(-1).tolist()

def uniform_pad(segm_list, fixed_length, type_list):
    corner_lengths = []
    corner_coords = []
    corner_labels = []
    for segm, type in zip(segm_list, type_list):
        length = fixed_length * 2   ### len(segm[0])
        corner_lengths.append(length)
        # print(segm[0])
        poly_ori = np.array(segm[0]).reshape(-1, 2)
        if type == 'polygon':
            coords, labels = uniformsample_with_label(poly_ori, fixed_length)
        else:
            coords, labels = uniformsample_polyline(poly_ori, fixed_length)
        corner_coords.append(torch.tensor(coords.flatten()))
        corner_labels.append(torch.tensor(labels))
    pt_coord = torch.stack(corner_coords)
    pt_cls = torch.stack(corner_labels)
    pt_length = torch.tensor(corner_lengths, dtype=torch.int64)
    return pt_coord, pt_cls, pt_length

def uniformsample_with_label(pgtnp_px2, newpnum):
    pnum, cnum = pgtnp_px2.shape
    assert cnum == 2

    idxnext_p = (np.arange(pnum, dtype=np.int32) + 1) % pnum
    pgtnext_px2 = pgtnp_px2[idxnext_p]
    edgelen_p = np.sqrt(np.sum((pgtnext_px2 - pgtnp_px2) ** 2, axis=1))
    edgeidxsort_p = np.argsort(edgelen_p)

    # two cases
    # we need to remove gt points
    # we simply remove shortest paths
    if pnum > newpnum:
        edgeidxkeep_k = edgeidxsort_p[pnum - newpnum:]
        edgeidxsort_k = np.sort(edgeidxkeep_k)
        pgtnp_kx2 = pgtnp_px2[edgeidxsort_k]
        point_labels = np.ones(newpnum)
        point_labels[::] = 1  # all points are original
        return pgtnp_kx2, point_labels
    # we need to add gt points
    # we simply add it uniformly
    else:
        edgenum = np.round(edgelen_p * newpnum / np.sum(edgelen_p)).astype(np.int32)
        for i in range(pnum):
            if edgenum[i] == 0:
                edgenum[i] = 1

        # after round, it may have 1 or 2 mismatch
        edgenumsum = np.sum(edgenum)
        if edgenumsum != newpnum:

            if edgenumsum > newpnum:
                id = -1
                passnum = edgenumsum - newpnum
                while passnum > 0:
                    edgeid = edgeidxsort_p[id]
                    if edgenum[edgeid] > passnum:
                        edgenum[edgeid] -= passnum
                        passnum -= passnum
                    else:
                        passnum -= edgenum[edgeid] - 1
                        edgenum[edgeid] -= edgenum[edgeid] - 1
                        id -= 1
            else:
                id = -1
                edgeid = edgeidxsort_p[id]
                edgenum[edgeid] += newpnum - edgenumsum

        assert np.sum(edgenum) == newpnum

        psample = []
        labels = []
        for i in range(pnum):
            pb_1x2 = pgtnp_px2[i:i + 1]
            pe_1x2 = pgtnext_px2[i:i + 1]

            pnewnum = edgenum[i]
            wnp_kx1 = np.arange(edgenum[i], dtype=np.float32).reshape(-1, 1) / edgenum[i]

            pmids = pb_1x2 * (1 - wnp_kx1) + pe_1x2 * wnp_kx1
            point_label = np.zeros(len(pmids))
            point_label[0] = 1  # original start point
            labels.append(point_label)
            psample.append(pmids)

        psamplenp = np.concatenate(psample, axis=0)
        labels = np.concatenate(labels, axis=0)
        return psamplenp, labels

def uniformsample_polyline(pgtnp_px2, newpnum):
    """
    对 polyline 进行均匀采样，不考虑首尾节点相连。

    参数:
        pgtnp_px2 (numpy.ndarray): 输入的 polyline 点集，形状为 (pnum, 2)。
        newpnum (int): 需要采样的总点数。

    返回:
        psamplenp (numpy.ndarray): 采样后的点集，形状为 (newpnum, 2)。
        labels (numpy.ndarray): 每个采样点的标签，形状为 (newpnum,)，1 表示原始点，0 表示插值点。
    """
    pnum, cnum = pgtnp_px2.shape
    assert cnum == 2

    # 计算相邻点之间的距离（不考虑首尾连接）
    idxnext_p = np.arange(pnum - 1, dtype=np.int32) + 1
    pgtnext_px2 = pgtnp_px2[idxnext_p]
    edgelen_p = np.sqrt(np.sum((pgtnext_px2 - pgtnp_px2[:-1]) ** 2, axis=1))
    edgeidxsort_p = np.argsort(edgelen_p)

    if pnum > newpnum:
        # 删除最短的边，保留新的点
        drop_num = pnum - newpnum
        drop_idx = edgeidxsort_p[:drop_num]
        drop_p_idx = np.ones(len(pgtnp_px2))
        drop_p_idx[drop_idx + 1] = 0.0
        drop_p_idx = drop_p_idx > 0
        pgtnp_kx2 = pgtnp_px2[drop_p_idx]
        point_labels = np.ones(newpnum)
        return pgtnp_kx2, point_labels
    else:
        # 计算每条边需要的采样点数
        edgenum = np.round(edgelen_p * (newpnum - pnum) / np.sum(edgelen_p)).astype(np.int32)

        edgenumsum = np.sum(edgenum) + pnum
        if edgenumsum != newpnum:
            # 调整点数差异
            if edgenumsum > newpnum:
                passnum = edgenumsum - newpnum
                # 根据边的长度对边进行排序，长边优先
                sorted_edgeids = np.argsort(edgelen_p)  # 从短到长排序

                for edgeid in sorted_edgeids:
                    if passnum <= 0:
                        break
                    # 优先减少长边的采样点数
                    if edgenum[edgeid] >= 1:
                        remove = 1  # 每次减少一个点
                        edgenum[edgeid] -= remove
                        passnum -= remove

            else:
                passnum = newpnum - edgenumsum
                # 当节点数不足时，增加采样点数
                for edgeid in range(len(edgenum)):
                    if passnum <= 0:
                        break
                    edgenum[edgeid] += passnum
                    passnum = 0

        # 确保最终点数合计为 newpnum
        # if np.sum(edgenum) + pnum != newpnum:
        #     print(pgtnp_px2, np.sum(edgenum) + pnum)
        assert np.sum(edgenum) + pnum == newpnum

        psample = []
        labels = []
        for i in range(pnum - 1):  # 不考虑首尾相连
            pb_1x2 = pgtnp_px2[i:i + 1]
            pe_1x2 = pgtnext_px2[i:i + 1]

            pnewnum = edgenum[i]
            wnp_kx1 = (np.arange(pnewnum, dtype=np.float32).reshape(-1, 1) + 1) / (pnewnum + 1)

            pmids = pb_1x2 * (1 - wnp_kx1) + pe_1x2 * wnp_kx1
            point_label = np.zeros(len(pmids) + 1)
            point_label[0] = 1  # 原始起点

            labels.append(point_label)
            psample.append(pb_1x2)
            psample.append(pmids)

        # add last point
        psample.append([pgtnp_px2[-1]])
        labels.append(np.array([1.0]))
        psamplenp = np.concatenate(psample, axis=0)
        labels = np.concatenate(labels, axis=0)
        return psamplenp, labels

def get_all_order_corners(corners):
    """Get all possible permutation of a polygon
    """
    length = int(len(corners) / 2)
    all_corners = torch.stack([corners.roll(i*2) for i in range(length)])
    return all_corners

def get_two_order_corners(corners):
    """Get all possible permutation of a polygon
    """
    r_corner = corners.clone().view(-1, 2)
    reversed_corners = r_corner.flip(0)
    reversed_corners_flat = reversed_corners.view(-1)
    all_corners = torch.stack([corners, reversed_corners_flat])
    return all_corners

def find_duplicate_coordinates(coordinates):
    seen = {}
    duplicates = []
    for idx, coord in enumerate(coordinates):
        key = tuple(coord)
        if key in seen:
            duplicates.append((seen[key], idx))
        seen[key] = idx
    return duplicates

def pad_gt_polys(gt_instances, num_queries_per_poly, img_size, device):
    """Pad the ground truth polygons so that they have a uniform length
    """
    h, w = img_size[0], img_size[1]
    room_targets = []
    # padding ground truth on-fly
    # gt_inst represent all instances in one image
    for gt_inst in gt_instances:
        room_dict = {}
        room_bbox = []
        room_corners = []
        corner_labels = []
        corner_lengths = []

        for box in gt_inst.gt_boxes:
            x0, y0, x1, y1 = box.unbind(-1)
            b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
            b = torch.stack(b, dim=-1)   # convert to [x_c,y_c,h,w]
            box = torch.clip(b, 0, h) / h
            room_bbox.append(box)

        # process every instance
        for _, poly in enumerate(gt_inst.gt_masks.polygons):
            # corners_ = poly[0].reshape(-1,2)
            # room_bbox.append(torch.tensor([corners_[:,0].min(), corners_[:,1].min(), corners_[:,0].max(), corners_[:,1].max()]).to(device))
            # segm = poly[0]
            # segm = [tuple(i) for i in segm]
            # # Determine if there are duplicate elements
            # results = find_duplicate_coordinates(segm)
            # if len(results) > 1:
            #     print(segm)
            corners = torch.from_numpy(poly[0]).to(device)
            corners = torch.clip(corners, 0, h) / h
            corner_lengths.append(len(corners))

            corners_pad = torch.zeros(num_queries_per_poly*2, device=device)
            if len(corners) > len(corners_pad):
                partial_cor = corners[:len(corners_pad)]
                corners_pad[:len(corners)] = partial_cor
            else:
                corners_pad[:len(corners)] = corners

            labels = torch.ones(int(len(corners)/2), dtype=torch.int64).to(device)
            labels_pad = torch.zeros(num_queries_per_poly, device=device)
            if len(labels) > len(labels_pad):
                partial_lab = labels[:len(labels_pad)]
                labels_pad[:len(labels)] = partial_lab
            else:
                labels_pad[:len(labels)] = labels
            room_corners.append(corners_pad)
            corner_labels.append(labels_pad)

        room_dict = {
            'bboxes': torch.stack(room_bbox),   # boxes
            'coords': torch.stack(room_corners),   # polygons
            'labels': torch.stack(corner_labels),   # corner classes
            'lengths': torch.tensor(corner_lengths, device=device),
            # 'semantic_labels': gt_inst.gt_classes   # classes
        }
        room_targets.append(room_dict)

    return room_targets

def pad_gt_polys_v2(gt_instances, num_queries_per_poly, device):
    """Pad the ground truth polygons so that they have a uniform length
    """

    room_targets = []
    # padding ground truth on-fly
    # gt_inst represent all instances in one image
    for gt_inst in gt_instances:
        room_dict = {}
        room_bbox = []
        room_corners = []
        corner_labels = []
        corner_lengths = []

        for box in gt_inst.gt_boxes:
            x0, y0, x1, y1 = box.unbind(-1)
            b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
            b = torch.stack(b, dim=-1)   # convert to [x_c,y_c,h,w]
            box = torch.clip(b, 0, 299) / 299
            room_bbox.append(box)

        # process every instance
        for _, poly in enumerate(gt_inst.gt_masks.polygons):
            # corners_ = poly[0].reshape(-1,2)
            # room_bbox.append(torch.tensor([corners_[:,0].min(), corners_[:,1].min(), corners_[:,0].max(), corners_[:,1].max()]).to(device))

            corners = torch.from_numpy(poly[0]).to(device)
            corners = torch.clip(corners, 0, 299) / 299
            corner_lengths.append(len(corners))

            corners_pad = torch.zeros(num_queries_per_poly*2, device=device)
            if len(corners) > len(corners_pad):
                partial_cor = corners[:len(corners_pad)]
                corners_pad[:len(corners)] = partial_cor
            else:
                corners_pad[:len(corners)] = corners

            labels = torch.ones(int(len(corners)/2), dtype=torch.int64).to(device)
            labels_pad = torch.zeros(num_queries_per_poly, device=device)
            if len(labels) > len(labels_pad):
                partial_lab = labels[:len(labels_pad)]
                labels_pad[:len(labels)] = partial_lab
            else:
                labels_pad[:len(labels)] = labels
            room_corners.append(corners_pad)
            corner_labels.append(labels_pad)

        room_dict = {
            'bboxes': torch.stack(room_bbox),   # boxes
            'coords': torch.stack(room_corners),   # polygons
            'labels': torch.stack(corner_labels),   # corner classes
            'lengths': torch.tensor(corner_lengths, device=device),
            'semantic_labels': gt_inst.gt_classes   # classes
        }
        room_targets.append(room_dict)

    return room_targets

def normal_pad(polys, poly_length):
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

    pt_coord = torch.stack(corner_coords).to(torch.float64)
    pt_cls = torch.stack(corner_labels).to(torch.float64)
    pt_length = torch.tensor(corner_lengths)

    return pt_coord, pt_cls, pt_length

import torch
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / union
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    # print('x2:',boxes1[:, 1] <= boxes1[:, 3])
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / area


def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)

def coord_iou(src_polys, tgt_polys, tgt_len):
    """
    Compute the coord iou of src_poly and tgt_poly.
    The src_prob is a [BxN, M] tensor.
    The tgt_poly is a [n, M] tensor.
    """
    cost_iou = torch.zeros([src_polys.shape[0], tgt_polys.shape[0]], device=src_polys.device)
    for i in range(src_polys.shape[0]):
        for j in range(tgt_polys.shape[0]):
            src_poly_single = src_polys[i, :tgt_len[j]]
            tgt_poly_single = tgt_polys[j, :tgt_len[j]]
            cost_iou[i, j] = calculate_iou(src_poly_single, tgt_poly_single)
    return cost_iou


def calculate_iou(src_poly_single, tgt_poly_single):
    src_poly_coord = Polygon(src_poly_single.reshape([-1,2]).cpu().detach().numpy()).buffer(0.01)
    tgt_poly_coord = Polygon(tgt_poly_single.reshape([-1,2]).cpu().detach().numpy()).buffer(0.01)
    intersection_area = src_poly_coord.intersection(tgt_poly_coord).area
    union_area = src_poly_coord.union(tgt_poly_coord).area
    return intersection_area / union_area


import numpy as np
from shapely.geometry import Polygon
from shapely.validation import make_valid
import torch


def polygon_iou(poly1, poly2):
    """
    计算两个多边形的 IoU 值。
    参数:
        poly1, poly2: Shapely Polygon 对象
    返回:
        IoU 值
    """
    inter_area = poly1.intersection(poly2).area
    union_area = poly1.union(poly2).area
    return inter_area / union_area if union_area > 0 else 0.0


def nms_polygons(polygons, scores, iou_threshold=0.5):
    """
    基于多边形 IoU 的非极大值抑制。
    参数:
        polygons: 多边形列表，每个多边形为一个顶点坐标列表，例如 [[[x1, y1], [x2, y2], ...], ...]
        scores: 每个多边形的置信度分数（与 `polygons` 对应）
        iou_threshold: IoU 阈值
    返回:
        保留的多边形的索引
    """
    # 将每个多边形转换为 Shapely Polygon 对象
    polygon_objects = [Polygon(poly) for poly in polygons]

    # 按分数从高到低排序
    indices = torch.argsort(scores, descending=True)
    keep = []

    while len(indices) > 0:
        # 当前分数最高的多边形索引
        current_idx = indices[0].item()
        keep.append(current_idx)

        # 当前多边形
        current_poly = polygon_objects[current_idx]

        # 获取其余多边形的索引和对象
        rest_indices = indices[1:]
        rest_polys = [polygon_objects[i] for i in rest_indices]

        # 计算 IoUs 以筛选高重叠的多边形
        ious = torch.tensor([polygon_iou(current_poly, poly) for poly in rest_polys])

        # 筛选 IoU 小于阈值的索引
        below_threshold_indices = rest_indices[ious < iou_threshold]

        # 更新 indices，以保留低 IoU 的多边形
        indices = below_threshold_indices

    return keep

def polygon_iou(poly1, poly2):
    """
    计算两个多边形的 IoU 值。
    参数:
        poly1, poly2: Shapely Polygon 对象
    返回:
        IoU 值
    """
    inter_area = poly1.intersection(poly2).area
    union_area = poly1.union(poly2).area
    return inter_area / union_area if union_area > 0 else 0.0

def filter_by_score(batch_vectors, batch_scores, score_threshold=0.2):
    """
    根据分数阈值过滤有效向量和对应分数。

    参数:
        batch_vectors (list[list]): 批量的向量列表，每个元素是一个向量的列表。
        batch_scores (list[list]): 批量的分数列表，每个元素是一个分数的列表。
        score_threshold (float): 分数的最低阈值。

    返回:
        tuple: (filtered_vectors, filtered_scores)
               过滤后的向量和分数，按批量返回。
    """
    filtered_vectors, filtered_scores = [], []

    for vectors, scores, masks in zip(batch_vectors, batch_scores):
        filtered = [(v, s) for v, s in zip(vectors, scores) if s > score_threshold]
        filtered_vectors.append([v for v, _ in filtered])
        filtered_scores.append([s for _, s in filtered])

    return filtered_vectors, filtered_scores

def nms_polygons_valid(polygons, scores, iou_threshold=0.5):
    """
    基于多边形 IoU 的非极大值抑制。
    参数:
        polygons: 多边形列表，每个多边形包含一组顶点的数组，例如 [[array1, array2, ...], [array1, array2, array3, ...], ...]
        scores: 每个多边形的置信度分数（与 `polygons` 对应）
        iou_threshold: IoU 阈值
    返回:
        保留的多边形的索引
    """
    valid_polygons = []
    valid_scores = []

    # 过滤掉无效的多边形
    for poly, score in zip(polygons, scores):
        polygon = Polygon([list(point) for point in poly])
        # 仅保留有效多边形
        if polygon.is_valid:
            valid_polygons.append(polygon)
            valid_scores.append(score)

    # 转换有效多边形的 scores 为 Tensor 并按分数从高到低排序
    scores_tensor = torch.tensor(valid_scores)
    indices = torch.argsort(scores_tensor, descending=True)
    keep = []

    while len(indices) > 0:
        # 当前分数最高的多边形索引
        current_idx = indices[0].item()
        keep.append(current_idx)

        # 当前多边形
        current_poly = valid_polygons[current_idx]

        # 获取其余多边形的索引和对象
        rest_indices = indices[1:]
        rest_polys = [valid_polygons[i] for i in rest_indices]

        # 计算 IoUs 以筛选高重叠的多边形
        ious = torch.tensor([polygon_iou(current_poly, poly) for poly in rest_polys])

        # 筛选 IoU 小于阈值的索引
        below_threshold_indices = rest_indices[ious < iou_threshold]

        # 更新 indices，以保留低 IoU 的多边形
        indices = below_threshold_indices

    return keep

def polygon_iou_nms(valid_vectors):
    room_polys = valid_vectors
    idx_img = []
    roompolylabel = torch.ones(len(room_polys))
    roompolygons = []
    for j in range(len(room_polys)):
        roompolygons.append(Polygon(room_polys[j]))
    for j in range(len(room_polys)):
        if roompolylabel[j] == 0:
            continue
        polygon1 = roompolygons[j]
        polygon1 = polygon1.buffer(0.01)
        for k in range(j + 1, len(room_polys)):
            polygon2 = roompolygons[k]
            polygon2 = polygon2.buffer(0.01)
            intersection_area = polygon1.intersection(polygon2).area
            union_area = polygon1.area + polygon2.area - intersection_area
            iou = intersection_area / union_area
            if iou > 0.1:
                if intersection_area / polygon1.area > 0.3 or intersection_area / polygon2.area > 0.3:

                    if intersection_area / polygon1.area > 0.3 and intersection_area / polygon2.area > 0.3:
                        if polygon1.area > polygon2.area:
                            roompolylabel[k] = 0
                        else:
                            roompolylabel[j] = 0
                    else:
                        if intersection_area / polygon1.area > 0.6:
                            roompolylabel[j] = 0
                        else:
                            roompolylabel[k] = 0
    for j in range(len(room_polys)):
        if roompolylabel[j] != 0:
            idx_img.append(j)
    return idx_img



# def nms_polygons_valid(polygons, scores, iou_threshold=0.5, high_score_threshold=0.9):
#     """
#     基于多边形 IoU 的非极大值抑制，同时保留高置信度目标。
#
#     参数:
#         polygons: 多边形列表，每个多边形包含一组顶点的数组，
#                   例如 [[array1, array2, ...], [array1, array2, array3, ...], ...]
#         scores: 每个多边形的置信度分数（与 `polygons` 对应）
#         iou_threshold: IoU 阈值
#         high_score_threshold: 高置信度阈值，当两个目标都超过此分数且 IoU 超过阈值时，两个目标均保留。
#
#     返回:
#         保留的多边形的索引
#     """
#     from shapely.geometry import Polygon
#     import torch
#
#     # 初始化有效的多边形和分数
#     valid_polygons = []
#     valid_scores = []
#
#     # 过滤掉无效的多边形
#     for poly, score in zip(polygons, scores):
#         polygon = Polygon([list(point) for point in poly])
#         if polygon.is_valid:  # 仅保留有效多边形
#             valid_polygons.append(polygon)
#             valid_scores.append(score)
#
#     # 转换有效多边形的 scores 为 Tensor 并按分数从高到低排序
#     scores_tensor = torch.tensor(valid_scores)
#     indices = torch.argsort(scores_tensor, descending=True)
#     keep = []
#
#     while len(indices) > 0:
#         current_idx = indices[0].item()  # 当前分数最高的多边形索引
#         keep.append(current_idx)
#
#         current_poly = valid_polygons[current_idx]  # 当前多边形
#         rest_indices = indices[1:]
#         rest_polys = [valid_polygons[i] for i in rest_indices]
#         rest_scores = [valid_scores[i] for i in rest_indices]
#
#         # 计算 IoUs
#         ious = torch.tensor([polygon_iou(current_poly, poly) for poly in rest_polys])
#
#         # 筛选 IoU 大于阈值的多边形
#         high_iou_mask = ious >= iou_threshold
#
#         # 对于 IoU 大于阈值的多边形，检查是否分数都超过高分阈值
#         to_keep_mask = high_iou_mask & (torch.tensor(rest_scores) <= high_score_threshold)
#
#         # 保留 IoU 小于阈值或符合高分条件的索引
#         below_threshold_indices = rest_indices[~high_iou_mask | to_keep_mask]
#
#         # 更新 indices
#         indices = below_threshold_indices
#
#     return keep