import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from util.poly_ops import get_all_order_corners, get_two_order_corners
from diff_ras.polygon import SoftPolygon
from util.bf_utils import get_union_box, rasterize_instances, POLY_LOSS_REGISTRY
from scipy.optimize import linear_sum_assignment
from PIL import Image, ImageDraw

def custom_L1_loss(src_polys, target_polys, target_len):
    """L1 loss for coordinates regression
    We only calculate the loss between valid corners since we filter out invalid corners in final results
    Args:
        src_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the matched predicted polygons coordinates
        target_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the target polygons coordinates
        target_len: list of size num_target_polys, each element indicates 2 * num_corners of this poly
    """
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        tgt_poly_single = target_polys[i, :target_len[i]]
        all_polys = get_all_order_corners(tgt_poly_single)
        total_loss += torch.cdist(src_polys[i, :target_len[i]].unsqueeze(0), all_polys , p=1).min()
    total_loss = total_loss/target_len.sum()
    return total_loss

def ordered_L1_loss_polyline(src_polys, target_polys):
    """L1 loss for coordinates regression
    We only calculate the loss between valid corners since we filter out invalid corners in final results
    Args:
        src_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the matched predicted polygons coordinates
        target_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the target polygons coordinates
        target_len: list of size num_target_polys, each element indicates 2 * num_corners of this poly
    """
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        tgt_poly_single = target_polys[i]
        all_polys = get_two_order_corners(tgt_poly_single)   # get two order points
        total_loss += torch.cdist(src_polys[i].unsqueeze(0), all_polys , p=1).min()
    total_loss = total_loss / (target_polys.shape[0] + 0.001)
    return total_loss

def ordered_cos_loss_polyline(src_polys, target_polys):
    """ Dir cosine similiarity loss
    pred (torch.Tensor): shape [num_samples, num_dir, num_coords]
    target (torch.Tensor): shape [num_samples, num_dir, num_coords]
    """
    loss_func = torch.nn.CosineEmbeddingLoss(reduction='none')
    num_samples, num_dir, num_coords = src_polys.shape
    tgt_param = target_polys.new_ones((num_samples, num_dir))
    tgt_param = tgt_param.flatten(0)
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        tgt_poly_single = target_polys[i]
        all_polys = get_two_order_corners(tgt_poly_single)   # get two order points
        dir_loss_1 = loss_func(src_polys[i], all_polys[0], tgt_param)
        dir_loss_2 = loss_func(src_polys[i], all_polys[1], tgt_param)
        total_loss += torch.min(dir_loss_1, dir_loss_2)
    total_loss = total_loss / target_polys.shape[0]
    return total_loss

    if target.numel() == 0:
        return pred.sum() * 0

    num_samples, num_dir, num_coords = pred.shape
    loss_func = torch.nn.CosineEmbeddingLoss(reduction='none')
    tgt_param = target.new_ones((num_samples, num_dir))
    tgt_param = tgt_param.flatten(0)
    two_order_polys = get_two_order_corners(target)
    loss = loss_func(pred.flatten(0, 1), target.flatten(0, 1), tgt_param)
    loss = loss.view(num_samples, num_dir)  # .mean()
    return loss

def custom_L1_loss_ordered(src_polys, target_polys, target_len):
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        tgt_poly_single = target_polys[i, :target_len[i]]
        # all_polys = get_all_order_corners(tgt_poly_single)
        total_loss += torch.cdist(src_polys[i, :target_len[i]].unsqueeze(0), tgt_poly_single.unsqueeze(0), p=1).min()
    total_loss = total_loss/target_len.sum()
    return total_loss

def sample_points_with_mask(mask_tensor, points_tensor):
    # 获取mask_tensor中值为1的索引
    sample_indices = torch.nonzero(mask_tensor).squeeze()

    # 将采样后的点坐标拼接成一维张量形式
    sampled_points = torch.zeros(sample_indices.size(0) * 2)
    for i, idx in enumerate(sample_indices):
        sampled_points[i*2:i*2+2] = points_tensor[idx*2:idx*2+2]

    return sampled_points

def balanced_L1_loss(src_polys, target_polys, target_pt_cls, weight_r=0.3):
    """L1 loss for coordinates regression
    We calculate the loss between valid corners and invalid corners with different weight.
    Args:
        src_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the matched predicted polygons coordinates
        target_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the target polygons coordinates
        target_len: list of size num_target_polys, each element indicates 2 * num_corners of this poly
    """
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        sampled_src_poly = sample_points_with_mask(target_pt_cls[i], src_polys[i])
        sampled_target_poly = sample_points_with_mask(target_pt_cls[i], target_polys[i])
        # tgt_poly_single = target_polys[i, :target_len[i]]
        if len(sampled_target_poly) < 1:
            all_polys = torch.zeros_like(sampled_src_poly.unsqueeze(0))
        else:
            all_polys = get_all_order_corners(sampled_target_poly)
        total_loss += torch.cdist(sampled_src_poly.unsqueeze(0), all_polys , p=1).min()
    # total_loss = total_loss/target_len.sum()
    total_loss = total_loss/(target_pt_cls.sum()*2)
    return total_loss

def L1_loss(src_polys, target_polys):
    """L1 loss for coordinates regression
    We calculate the loss between valid corners and invalid corners with different weight.
    Args:
        src_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the matched predicted polygons coordinates
        target_polys: Tensor of dim [num_target_polys, num_queries_per_poly*2] with the target polygons coordinates
        target_len: list of size num_target_polys, each element indicates 2 * num_corners of this poly
    """
    total_loss = 0.
    for i in range(target_polys.shape[0]):
        all_polys = get_all_order_corners(target_polys[i])
        total_loss += torch.cdist(src_polys[i].unsqueeze(0), all_polys, p=1).min()
    # total_loss = total_loss/target_len.sum()
    total_loss = total_loss/(target_polys.flatten().shape[0])
    return total_loss

def binary_cross_entropy_with_all_order(src_logits, target_classes):
    total_loss = 0.
    length = int(src_logits.shape[-1])
    for i in range(target_classes.shape[0]):
        all_orders = torch.stack([src_logits[i].roll(j) for j in range(length)])
        total_loss += F.binary_cross_entropy_with_logits(src_logits[i].unsqueeze(0).repeat(all_orders.shape[0],1), all_orders).min()
        # total_loss += torch.cdist(src_logits[i].unsqueeze(0), all_orders, p=1).min()
    # total_loss = total_loss/target_len.sum()
    total_loss = total_loss/(target_classes.shape[0])
    return total_loss
    
class ClippingStrategy(nn.Module):
    def __init__(self, cfg, is_boundary=False):
        super().__init__()

        self.register_buffer("laplacian", torch.tensor(
            [-1, -1, -1, -1, 8, -1, -1, -1, -1],
            dtype=torch.float32).reshape(1, 1, 3, 3))

        self.is_boundary = is_boundary
        self.side_lengths = np.array([64, 64, 64, 64, 64, 64, 64, 64]).reshape(-1, 2)

    # not used.
    def _extract_target_boundary(self, masks, shape):
        boundary_targets = F.conv2d(masks.unsqueeze(1), self.laplacian, padding=1)
        boundary_targets = boundary_targets.clamp(min=0)
        boundary_targets[boundary_targets > 0.1] = 1
        boundary_targets[boundary_targets <= 0.1] = 0

        # odd? only if the width doesn't match?
        if boundary_targets.shape[-2:] != shape:
            boundary_targets = F.interpolate(
                boundary_targets, shape, mode='nearest')

        return boundary_targets

    def forward(self, instances, clip_boxes=None, lid=0):                
        device = self.laplacian.device

        gt_masks = []

        if clip_boxes is not None:
            clip_boxes = torch.split(clip_boxes, [len(inst) for inst in instances], dim=0)
            
        for idx, instances_per_image in enumerate(instances):
            if len(instances_per_image) == 0:
                continue

            if clip_boxes is not None:
                # todo, need to support rectangular boxes.
                gt_masks_per_image = instances_per_image.gt_masks.crop_and_resize(
                    clip_boxes[idx].detach(), self.side_lengths[lid][0])
            else:
                gt_masks_per_image = instances_per_image.gt_masks.rasterize_no_crop(self.side_length).to(device)

            # A tensor of shape (N, M, M), N=#instances in the image; M=mask_side_len
            gt_masks.append(gt_masks_per_image)

        return torch.cat(gt_masks).squeeze(1)

def dice_loss(input, target):
    smooth = 1.

    iflat = input.reshape(-1)
    tflat = target.reshape(-1)
    intersection = (iflat * tflat).sum()
    
    return 1 - ((2. * intersection + smooth) /
              (iflat.sum() + tflat.sum() + smooth))

def dice_loss_no_reduction(input, target):
    smooth = 1.

    iflat = input.flatten(-2,-1) # [200, 4096]
    tflat = target.flatten(-2,-1) # [200, 4096]
    intersection = (iflat * tflat).sum(1) # [200]
    
    return 1 - ((2. * intersection + smooth) /
              (iflat.sum(1) + tflat.sum(1) + smooth))


@POLY_LOSS_REGISTRY.register()
class MaskRasterizationLoss(nn.Module):
    def __init__(self, res, use_all_points=True):
        super().__init__()

        self.register_buffer("rasterize_at", torch.from_numpy(np.array([res, res, res, res, res, res, res, res]).reshape(-1, 2)))

        self.inv_smoothness_schedule = (0.1,)
        self.inv_smoothness = self.inv_smoothness_schedule[0]
        self.inv_smoothness_iter = ()
        self.inv_smoothness_idx = 0
        self.iter = 0

        self.use_all_points = use_all_points

        # whether to invoke our own rasterizer in "hard" mode.
        self.use_rasterized_gt = True
        
        self.pred_rasterizer = SoftPolygon(inv_smoothness=self.inv_smoothness, mode="mask")   # mask
        self.clip_to_proposal = False
        self.predict_in_box_space = True
        
        if self.clip_to_proposal or not self.use_rasterized_gt:
            self.clipper = ClippingStrategy(cfg=None)
            self.gt_rasterizer = None
        else:
            self.gt_rasterizer = SoftPolygon(inv_smoothness=1.0, mode="hard_mask")   # boundary, mask, hard_mask

        self.offset = 0.5
        self.loss_fn = dice_loss
        self.name = "mask"

    def _create_targets(self, instances, clip_boxes=None, lid=0):
        if self.clip_to_proposal or not self.use_rasterized_gt:
            targets = self.clipper(instances, clip_boxes=clip_boxes, lid=lid)            
        else:            
            targets = rasterize_instances(self.gt_rasterizer, instances, self.rasterize_at)
            
        return targets

    def forward(self, preds, targets, target_pt_cls, target_len, lid=0):

        resolution = self.rasterize_at[lid]

        target_masks = []
        pred_masks = []
        for i in range(targets.shape[0]):
            # original

            tgt_poly_single = targets[i, :target_len[i]].view(-1, 2).unsqueeze(0)
            pred_poly_single = preds[i, :target_len[i]].view(-1, 2).unsqueeze(0)

            # tgt_poly_single = sample_points_with_mask(target_pt_cls[i], targets[i]).view(-1, 2).unsqueeze(0).to(preds.device)
            # pred_poly_single = sample_points_with_mask(target_pt_cls[i], preds[i]).view(-1, 2).unsqueeze(0).to(preds.device)
            if self.use_all_points:
                tgt_poly_single = targets[i].view(-1, 2).unsqueeze(0).to(preds.device)
                pred_poly_single = preds[i].view(-1, 2).unsqueeze(0).to(preds.device)

            tgt_mask = self.gt_rasterizer(tgt_poly_single * float(resolution[1].item()), resolution[1].item(), resolution[0].item(), 1.0)
            tgt_mask = (tgt_mask + 1)/2

            pred_mask = self.pred_rasterizer(pred_poly_single * float(resolution[1].item()), resolution[1].item(), resolution[0].item(), 1.0)

            target_masks.append(tgt_mask)
            pred_masks.append(pred_mask)

        pred_masks = torch.stack(pred_masks)   # n,1,64,64
        target_masks = torch.stack(target_masks)
            
        return self.loss_fn(pred_masks, target_masks)


class MaskRasterizationCost(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.register_buffer("rasterize_at", torch.from_numpy(np.array([64, 64, 64, 64, 64, 64, 64, 64]).reshape(-1, 2)))
        # self.register_buffer("rasterize_at", torch.from_numpy(np.array([128, 128, 128, 128, 128, 128, 128, 128]).reshape(-1, 2)))
        self.inv_smoothness_schedule = (0.1,)
        self.inv_smoothness = self.inv_smoothness_schedule[0]
        self.inv_smoothness_iter = ()
        self.inv_smoothness_idx = 0
        self.iter = 0

        self.pred_rasterizer = SoftPolygon(inv_smoothness=self.inv_smoothness, mode="mask")

        # whether to invoke our own rasterizer in "hard" mode.
        self.use_rasterized_gt = True
        
        self.gt_rasterizer = SoftPolygon(inv_smoothness=1.0, mode="hard_mask")
        
        self.offset = 0.5
        self.loss_fn = dice_loss_no_reduction
        self.name = "mask"

    def mask_iou(
        self,
        mask1: torch.Tensor,
        mask2: torch.Tensor,
        ) -> torch.Tensor:
        """
        Inputs:
        mask1: NxHxW torch.float32. Consists of [0, 1]
        mask2: NxHxW torch.float32. Consists of [0, 1]
        Outputs:
        ret: NxM torch.float32. Consists of [0 - 1]
        """

        N, H, W = mask1.shape
        M, H, W = mask2.shape

        mask1 = mask1.view(N, H*W)
        mask2 = mask2.view(M, H*W)

        intersection = torch.matmul(mask1, mask2.t())

        area1 = mask1.sum(dim=1).view(1, -1)
        area2 = mask2.sum(dim=1).view(1, -1)

        union = (area1.t() + area2) - intersection

        ret = torch.where(
            union == 0,
            torch.tensor(0., device=mask1.device),
            intersection / union,
        )

        return ret

    def forward(self, preds, targets, target_len, lid=0):

        resolution = self.rasterize_at[lid]

        target_masks = []
        pred_masks = []

        cost_mask = torch.zeros([preds.shape[0], targets.shape[0]], device=preds.device)

        for i in range(targets.shape[0]):

            tgt_poly_single = targets[i, :target_len[i]].view(-1, 2).unsqueeze(0)
            pred_poly_all = preds[:,:target_len[i]].view(preds.shape[0], -1, 2)

            tgt_mask = self.gt_rasterizer(tgt_poly_single * float(resolution[1].item()), resolution[1].item(), resolution[0].item(), 1.0)
            pred_masks = self.pred_rasterizer(pred_poly_all * float(resolution[1].item()), resolution[1].item(), resolution[0].item(), 1.0)

            tgt_mask = (tgt_mask + 1)/2
            tgt_masks = tgt_mask.repeat(preds.shape[0], 1, 1)

            cost_mask[:, i] = self.loss_fn(tgt_masks, pred_masks) 
 
            
        return cost_mask

def frechet_loss_simple(pred, gt):
    """
    版本1：直接计算对应点对的最大距离（高效实现）
    pred/gt形状：(n, m, 2)
    返回标量损失，支持反向传播
    """
    # 计算对应点之间的欧氏距离
    distances = torch.norm(pred - gt, p=2, dim=-1)  # (n, m)

    # 取每个实例的最大距离
    max_distances = torch.max(distances, dim=1)[0]  # (n,)

    # 返回平均损失
    return torch.mean(max_distances)

class DMLoss(nn.Module):
    def __init__(self, type='l1', poly_len=40):
        type_list = {'l1': torch.nn.functional.l1_loss, 'smooth_l1': torch.nn.functional.smooth_l1_loss}
        self.crit = type_list[type]
        self.poly_len = poly_len
        super(DMLoss, self).__init__()

    def compute_distance(self, pred_poly, gt_poly):
        pred_poly_expand = pred_poly.unsqueeze(1)
        gt_poly_expand = gt_poly.unsqueeze(2)
        gt_poly_expand = gt_poly_expand.expand(gt_poly_expand.size(0), gt_poly_expand.size(1),
                                               pred_poly_expand.size(2), gt_poly_expand.size(3))
        pred_poly_expand = pred_poly_expand.expand(pred_poly_expand.size(0), gt_poly_expand.size(1),
                                                   pred_poly_expand.size(2), pred_poly_expand.size(3))
        distance = torch.sum((pred_poly_expand - gt_poly_expand) ** 2, dim=3)
        return distance

    def lossGt2NearestPred(self, pred_poly, gt_poly):
        distance_pred_gt = self.compute_distance(pred_poly, gt_poly)
        index_pred = torch.min(distance_pred_gt, dim=2)[1]
        index_0 = torch.arange(index_pred.size(0))
        index_0 = index_0.unsqueeze(1).expand(index_pred.size(0), index_pred.size(1))
        # coord loss
        loss_coord = self.crit(pred_poly[index_0, index_pred, :], gt_poly, reduction='none')
        # structure loss (frechet distance)
        # loss_structure = torch.norm(pred_poly[index_0, index_pred, :] - gt_poly, p=2, dim=-1)

        # cos loss
        loss_dir = pts_dir_cos_loss(pred_poly[index_0, index_pred, :], gt_poly, None)

        return loss_coord, loss_dir

    def setloss(self, pred_poly, gt_poly, keyPointsMask):
        keyPointsMask_coord = keyPointsMask.unsqueeze(2).expand(keyPointsMask.size(0), keyPointsMask.size(1), 2)
        loss_coord, loss_cos = self.lossGt2NearestPred(pred_poly, gt_poly)   #  loss_frechet

        l_coord = torch.sum(loss_coord * keyPointsMask_coord) / (torch.sum(keyPointsMask_coord) + 1)
        # l_frechet = torch.sum(torch.max(loss_frechet * keyPointsMask, dim=-1)[0]) / pred_poly.size(0)

        l_cos = torch.sum(loss_cos * keyPointsMask) / (torch.sum(keyPointsMask) + 1)
        # loss_set2set = l1 + l2
        # return loss_set2set / 2.   # self.poly_len *
        return l_coord, l_cos   # l_frechet   #, l_cos   # * self.poly_len    # / gt_poly.size(0)

    def forward(self, pred_polys, gt_polys, keyPointsMask):
        return self.setloss(pred_polys, gt_polys, keyPointsMask)

def pivot_dynamic_matching(cost: np.array):
    # Time complexity: O(m*n)
    m, n = cost.shape
    assert m <= n

    min_cost = np.ones((m, n)) * np.inf
    mem_sort_value = np.ones((m, n)) * np.inf
    match_res1 = [[] for _ in range(n)]
    match_res2 = [[] for _ in range(n)]

    # initialization
    for j in range(0, n - m + 1):
        match_res1[j] = [0]
        mem_sort_value[0][j] = cost[0][0]
        if j == 0:
            min_cost[0][j] = cost[0][0]

    for i in range(1, m):
        for j in range(i, n - m + i + 1):
            min_cost[i][j] = mem_sort_value[i - 1][j - 1] + cost[i][j]
            if min_cost[i][j] < mem_sort_value[i][j - 1]:
                mem_sort_value[i][j] = min_cost[i][j]
                if i < m - 1:
                    match_res2[j] = match_res1[j - 1] + [j]
            else:
                mem_sort_value[i][j] = mem_sort_value[i][j - 1]
                if i < m - 1:
                    match_res2[j] = match_res2[j - 1]
        if i < m - 1:
            match_res1, match_res2 = match_res2.copy(), [[] for _ in range(n)]

    total_cost = min_cost[-1][-1]
    final_match_res = match_res1[-2] + [n - 1]
    return total_cost, final_match_res

class DMLoss_all(nn.Module):
    def __init__(self, type='l1', poly_len=40):
        type_list = {'l1': torch.nn.functional.l1_loss, 'smooth_l1': torch.nn.functional.smooth_l1_loss}
        self.match_crit = type_list[type]
        self.poly_len = poly_len
        super(DMLoss_all, self).__init__()

    def setloss(self, pred_poly, gt_poly, keyPointsMask):
        loss_match_total = 0.0
        for i in range(len(pred_poly)):
            pred_poly_i, gt_poly_i, keyPointsMask_i = pred_poly[i], gt_poly[i], keyPointsMask[i]
            gt_poly_i = gt_poly_i[keyPointsMask_i > 0]
            n_gt_pt = len(gt_poly_i)
            cost_mat = torch.cdist(gt_poly_i, pred_poly_i, p=1)
            _, matched_pt_idx = pivot_dynamic_matching(cost_mat.detach().cpu().numpy())
            matched_pt_idx = torch.tensor(matched_pt_idx)

            # match points loss
            loss_match = self.match_crit(pred_poly_i[matched_pt_idx], gt_poly_i, reduction='mean')
            # loss_match = (loss_match).sum()
            loss_match_total += loss_match

        loss_match_mean = loss_match_total / len(pred_poly)

        return loss_match_mean


    def forward(self, pred_polys, gt_polys, keyPointsMask):
        return self.setloss(pred_polys, gt_polys, keyPointsMask)

class DMLoss_v2(nn.Module):
    def __init__(self, type='l1', poly_len=40):
        type_list = {'l1': torch.nn.functional.l1_loss, 'smooth_l1': torch.nn.functional.smooth_l1_loss}
        self.crit = type_list[type]
        self.poly_len = poly_len
        super(DMLoss_v2, self).__init__()

    def setloss(self, pred_poly, gt_poly, keyPointsMask):
        loss_match_total = 0.0
        loss_match_dir_total = 0.0
        for i in range(len(pred_poly)):
            pred_poly_i, gt_poly_i, keyPointsMask_i = pred_poly[i], gt_poly[i], keyPointsMask[i]
            gt_poly_i = gt_poly_i[keyPointsMask_i > 0]
            n_gt_pt = len(gt_poly_i)
            cost_mat = torch.cdist(gt_poly_i, pred_poly_i, p=1)
            _, matched_pt_idx = pivot_dynamic_matching(cost_mat.detach().cpu().numpy())
            matched_pt_idx = torch.tensor(matched_pt_idx)

            # match points loss
            loss_match = self.crit(pred_poly_i[matched_pt_idx], gt_poly_i, reduction='mean')
            loss_match_total += loss_match
            # match dir loss
            loss_match_dir = pts_dir_cos_loss_mean(pred_poly_i[matched_pt_idx], gt_poly_i)
            loss_match_dir_total += loss_match_dir

        loss_match_mean = loss_match_total / len(pred_poly)
        loss_match_dir_mean = loss_match_dir_total / len(pred_poly)

        return loss_match_mean, loss_match_dir_mean


    def forward(self, pred_polys, gt_polys, keyPointsMask):
        return self.setloss(pred_polys, gt_polys, keyPointsMask)




def point_sigmoid_focal_loss(inputs, targets,  alpha, gamma):
    num_inst = inputs.size(0)
    inputs = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(
        inputs, targets, reduction="none")
    p_t = inputs * targets + (1 - inputs) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    # f = loss.mean((1, 2)).sum() / num_inst
    return loss.mean()

def pts_dir_cos_loss(pred, target, label):
    """ Dir cosine similiarity loss
    pred (torch.Tensor): shape [num_samples, num_dir, num_coords]
    target (torch.Tensor): shape [num_samples, num_dir, num_coords]
    label (torch.Tensor): shape [num_samples, num_dir]
    """
    if target.numel() == 0:
        return pred.sum() * 0

    num_samples, num_dir, num_coords = pred.shape
    loss_func = torch.nn.CosineEmbeddingLoss(reduction='none')
    tgt_param = target.new_ones((num_samples, num_dir))
    tgt_param = tgt_param.flatten(0)
    loss = loss_func(pred.flatten(0, 1), target.flatten(0, 1), tgt_param)
    loss = loss.view(num_samples, num_dir)  # .mean()
    #
    # label = label.flatten(0, 1)
    # loss = torch.sum(loss * label) / (torch.sum(label) + 1)
    return loss

def pts_dir_cos_loss_mean(pred, target):
    """ Dir cosine similiarity loss
    pred (torch.Tensor): shape [num_samples, num_dir, num_coords]
    target (torch.Tensor): shape [num_samples, num_dir, num_coords]
    label (torch.Tensor): shape [num_samples, num_dir]
    """
    if target.numel() == 0:
        return pred.sum() * 0

    num_dir, num_coords = pred.shape
    loss_func = torch.nn.CosineEmbeddingLoss(reduction='none')
    tgt_param = target.new_ones(num_dir)
    tgt_param = tgt_param.flatten(0)
    loss = loss_func(pred, target, tgt_param)
    loss = loss.view(num_dir).mean()
    #
    # label = label.flatten(0, 1)
    # loss = torch.sum(loss * label) / (torch.sum(label) + 1)
    return loss

class match_label_loss(nn.Module):
    def __init__(self, type='bce_loss', poly_len=40):
        type_list = {'bce_loss': F.binary_cross_entropy_with_logits, 'focal_loss': torch.nn.functional.smooth_l1_loss}
        self.crit = type_list[type]
        self.poly_len = poly_len
        self.coord_weight = 5
        self.class_weight = 1
        super(match_label_loss, self).__init__()

    def compute_cost_coord(self, pred_poly, gt_poly):
        pred_poly_expand = pred_poly.unsqueeze(1)
        gt_poly_expand = gt_poly.unsqueeze(2)
        gt_poly_expand = gt_poly_expand.expand(gt_poly_expand.size(0), gt_poly_expand.size(1),
                                               pred_poly_expand.size(2), gt_poly_expand.size(3))
        pred_poly_expand = pred_poly_expand.expand(pred_poly_expand.size(0), gt_poly_expand.size(1),
                                                   pred_poly_expand.size(2), pred_poly_expand.size(3))
        distance = torch.sum(torch.abs(pred_poly_expand - gt_poly_expand), dim=3)   # l2 -> l1
        return distance

    def compute_cost_cls(self, pred_logits, gt_labels):
        pred_label_expand = pred_logits.unsqueeze(1)
        gt_label_expand = gt_labels.unsqueeze(2)
        gt_label_expand = gt_label_expand.expand(gt_label_expand.size(0), gt_label_expand.size(1), pred_label_expand.size(2))
        pred_label_expand = pred_label_expand.expand(pred_label_expand.size(0), gt_label_expand.size(1), pred_label_expand.size(2))
        distance = torch.abs(pred_label_expand - gt_label_expand)  # l2 -> l1
        return distance

    def lossGt2NearestPred(self, pred_poly, gt_poly, pred_logits, gt_labels):
        cost_coord = self.compute_cost_coord(pred_poly, gt_poly)
        cost_cls = self.compute_cost_cls(pred_logits.sigmoid(), gt_labels)
        cost = self.coord_weight * cost_coord + self.class_weight * cost_cls

        index_pred = torch.min(cost, dim=2)[1]
        index_0 = torch.arange(index_pred.size(0))
        index_0 = index_0.unsqueeze(1).expand(index_pred.size(0), index_pred.size(1))

        loss_gt_to_nearestpred = self.crit(pred_logits[index_0, index_pred], gt_labels, reduction='none')
        return loss_gt_to_nearestpred

    def forward(self, pred_polys, gt_polys, pred_logits, gt_labels):
        # keyPointsMask = gt_labels.unsqueeze(2).expand(gt_labels.size(0), gt_labels.size(1), 2)
        keyPointsMask = gt_labels
        lossGt2NearestPred = self.lossGt2NearestPred(pred_polys, gt_polys, pred_logits, gt_labels)
        loss = torch.sum(lossGt2NearestPred * keyPointsMask) / (torch.sum(keyPointsMask) + 1)
        return loss

class match_label_loss_v2(nn.Module):
    def __init__(self, type='bce_loss', poly_len=40):
        type_list = {'bce_loss': F.binary_cross_entropy_with_logits, 'focal_loss': torch.nn.functional.smooth_l1_loss}
        self.crit = type_list[type]
        self.poly_len = poly_len
        self.coord_weight = 5
        self.class_weight = 1
        super(match_label_loss_v2, self).__init__()

    def setloss(self, pred_polys, gt_polys, pred_logits, gt_labels):
        loss_match_total = 0.0
        # loss_collinear_total = 0.0
        for i in range(len(pred_polys)):
            pred_poly_i, gt_poly_i, pred_logit_i, gt_label_i = pred_polys[i], gt_polys[i], pred_logits[i], gt_labels[i]
            gt_poly_i = gt_poly_i[gt_label_i > 0]
            gt_label_i = gt_label_i[gt_label_i > 0]
            n_gt_pt = len(gt_poly_i)
            weight_pt = torch.ones((n_gt_pt), device=gt_polys.device)
            # weight_pt[0] += self.coe_endpts
            # weight_pt[-1] += self.coe_endpts
            cost_mat_coord = torch.cdist(gt_poly_i, pred_poly_i, p=1)
            cost_mat_cls = torch.cdist(gt_label_i.unsqueeze(1), pred_logit_i.sigmoid().unsqueeze(1).to(torch.float64), p=1)
            cost_mat = self.coord_weight * cost_mat_coord + self.class_weight * cost_mat_cls
            _, matched_pt_idx = pivot_dynamic_matching(cost_mat.detach().cpu().numpy())
            matched_pt_idx = torch.tensor(matched_pt_idx)

            # match points loss
            loss_match = self.crit(pred_poly_i[matched_pt_idx], gt_poly_i, reduction='mean')   #.sum(dim=-1)
            # loss_match = (loss_match * weight_pt).sum() / weight_pt.sum()
            loss_match_total += loss_match

            # interpolate points loss
            # loss_collinear_total += self.interpolate_loss(pred_poly_i, gt_poly_i, matched_pt_idx)

        loss_match_mean = loss_match_total / len(pred_polys)
        # loss_collinear_mean = loss_collinear_total / len(pred_poly)

        return loss_match_mean   #, loss_collinear_mean

    def forward(self, pred_polys, gt_polys, pred_logits, gt_labels):
        return self.setloss(pred_polys, gt_polys, pred_logits, gt_labels)



class mask_rasterization_loss(nn.Module):
    def __init__(self, h, w, render_width=5):
        super().__init__()
        self.img_size = (h, w)
        self.loss_fn = dice_loss
        self.render_width = render_width

    def vec2mask(self, vectors, img_h, img_w):
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        vectors = [v.detach().cpu().numpy() for v in vectors]

        # 将 numpy 数组转为 Pillow 图像对象
        img = Image.fromarray(mask.astype(np.uint8))

        draw = ImageDraw.Draw(img)

        # 绘制多边形
        for vector in vectors:
            vector = [tuple(pt) for pt in vector]  # 转换为元组
            draw.line(vector, fill=1, width=self.render_width)

        # 将 Pillow 图像转回 numpy 数组
        mask = np.array(img)
        return mask

    def forward(self, preds, targets):

        target_masks = []
        pred_masks = []
        for i in range(targets.shape[0]):

            # original
            tgt_poly_single = [targets[i].view(-1, 2)]
            pred_poly_single = [preds[i].view(-1, 2)]

            tgt_mask = self.vec2mask(tgt_poly_single, self.img_size[0], self.img_size[1])[None, :, :]

            pred_mask = self.vec2mask(pred_poly_single, self.img_size[0], self.img_size[1])[None, :, :]

            target_masks.append(torch.from_numpy(tgt_mask))
            pred_masks.append(torch.from_numpy(pred_mask))

        pred_masks = torch.stack(pred_masks).to(preds.device)  # n,1,64,64
        target_masks = torch.stack(target_masks).to(preds.device)

        return self.loss_fn(pred_masks, target_masks)