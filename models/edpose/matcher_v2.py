import torch, os
from scipy.optimize import linear_sum_assignment
from torch import nn
from .utils import OKSLoss
import numpy as np
from util.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

def get_all_order_corners(corners):
    """Get all possible permutation of a polygon
    """
    length = int(len(corners) / 2)
    all_corners = torch.stack([corners.roll(i*2) for i in range(length)])
    return all_corners

class HungarianMatcher(nn.Module):
    def __init__(self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1, cost_coord: float = 1, cost_points_cls: float = 1, focal_alpha=0.25, num_body_points=17):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        #--------------------------------------
        self.cost_coord = cost_coord  # polygon
        self.cost_points_cls = cost_points_cls  # polygon

        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

        self.focal_alpha = focal_alpha
        self.num_body_points=num_body_points

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs["pred_logits"].shape[:2]
        out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()
        out_bbox = outputs["pred_boxes"].flatten(0, 1)
        src_coord = outputs["pred_keypoints"].flatten(0, 1)
        src_logits = outputs['pred_pt_cls'].flatten(0, 1)

        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes"] for v in targets])
        #--------------------------------------------------------
        target_polys = torch.cat([v['pt_coord'] for v in targets])
        target_len = torch.cat([v['pt_length'] for v in targets], dim=0)
        target_pt_cls = torch.cat([v['pt_cls'] for v in targets], dim=0)

        # Compute the classification cost.
        alpha = self.focal_alpha
        gamma = 2.0
        neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]

        # Compute the L1 cost between boxes
        cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)

        # Compute the giou cost between boxes
        cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        #--------------------------------------------------------------------
        # Compute the point_cls cost between polygon
        cost_point_cls = torch.cdist(src_logits.to(torch.float32), target_pt_cls.to(torch.float32), p=1)

        # Compute the coord cost between polygon
        cost_coords = torch.zeros([src_coord.shape[0], target_polys.shape[0]], device=src_coord.device, dtype=torch.float32)
        for i in range(target_polys.shape[0]):
            tgt_polys_single = target_polys[i, :target_len[i]]
            all_polys = get_all_order_corners(tgt_polys_single).to(torch.float32)
            cost_coords[:, i] = torch.cdist(src_coord[:, :target_len[i]], all_polys, p=1).min(axis=-1)[0]
        #-----------------------------------------------------------------------
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou + self.cost_coord * cost_coords + self.cost_points_cls * cost_point_cls
        C = C.view(bs, num_queries, -1).cpu()
        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]


        if tgt_ids.shape[0] > 0:
            cost_mean_dict = {
                'class': cost_class.mean(),
                'bbox': cost_bbox.mean(),
                'giou': cost_giou.mean(),
                # "keypoints": cost_keypoints.mean()
            }
        else:
            cost_mean_dict = {
                'class': torch.zeros_like(cost_class.mean()),
                'bbox': torch.zeros_like(cost_bbox.mean()),
                'giou': torch.zeros_like(cost_giou.mean()),
                # 'keypoints': torch.zeros_like(cost_keypoints.mean()),
            }

        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in
                indices], cost_mean_dict




def build_matcher(args):
    if args.matcher_type == 'HungarianMatcher':
        return HungarianMatcher(
            cost_class=args.set_cost_class, cost_bbox=args.set_cost_bbox, cost_giou=args.set_cost_giou,
            cost_coord=args.set_cost_coord, cost_points_cls=args.set_cost_points_cls, num_body_points=args.num_body_points,
        )
    else:
        raise NotImplementedError("Unknown args.matcher_type: {}".format(args.matcher_type))