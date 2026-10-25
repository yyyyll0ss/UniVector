import math
import os
import sys
from typing import Iterable
import os.path as osp
from util.utils import to_device
import torch
import util.misc as utils
# from datasets.coco_eval import CocoEvaluator
from datasets.coco_eval_crowdai import CocoEvaluator
from util import box_ops, keypoint_ops
from shapely.geometry import Polygon
import numpy as np
from skimage.measure import label, regionprops
from pycocotools import mask as coco_mask
import json

from evaluate.s3d_floorplan_eval.Evaluator.Evaluator import Evaluator
from evaluate.s3d_floorplan_eval.options import MCSSOptions
from evaluate.s3d_floorplan_eval.DataRW.S3DRW import S3DRW
from evaluate.s3d_floorplan_eval.DataRW.wrong_annotatios import wrong_s3d_annotations_list
import copy

from evaluate.scenecad_eval.Evaluator import Evaluator_SceneCAD
from models.edpose.challenge_metrics.eval_metric import generate_graph_from_polygons_multiVec, thr_eval_multiVec, entropy_conn_multiVec, APLS_multiVec
from models.edpose.road_boundary_metrics.eval_metric import generate_graph_from_polygons, thr_eval, entropy_conn, APLS
from evaluate.wireframe_evaluation.eval_fscore_wireframe import calculate_fscore
from evaluate.wireframe_evaluation.eval_sAP_wireframe import calculate_sAP

from models.edpose.postprocesses import vec2mask
import matplotlib.pyplot as plt


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, start_epoch_dml: int, max_norm: float = 0,
                    wo_class_error=False, lr_scheduler=None, args=None, logger=None, ema_m=None):
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False

    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    _cnt = 0
    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)
            loss_dict = criterion(outputs, targets)
            weight_dict = criterion.weight_dict.copy()

            if epoch < start_epoch_dml:
                for k in loss_dict.keys():
                    if 'match' in k:
                        weight_dict[k] = 0.0

            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        ##
        # for name, param in model.named_parameters():
        #     if param.grad is None:
        #         print(name)
        ##

        # amp backward function
        if args.amp:
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.zero_grad()
            losses.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()



        if args.onecyclelr:
            lr_scheduler.step()
        if args.use_ema:
            if epoch >= args.ema_epoch:
                ema_m.update(model)

        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break
    if getattr(criterion, 'loss_weight_decay', False):
        criterion.loss_weight_decay(epoch=epoch)
    if getattr(criterion, 'tuning_matching', False):
        criterion.tuning_matching(epoch)

    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if getattr(criterion, 'loss_weight_decay', False):
        resstat.update({f'weight_{k}': v for k,v in criterion.weight_dict.items()})
    return resstat



@torch.no_grad()
def evaluate(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, dataset_name, wo_class_error=False, args=None, logger=None):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    if args.dataset_file == 'crowdai':
        from datasets.coco_eval_crowdai import CocoEvaluator
        iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())  ###
        coco_evaluator = CocoEvaluator(base_ds, iou_types)  ###

    ann_results = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict


        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)
        # metric_logger.update(class_error=loss_dict_reduced['class_error_enc'])   ### class_error_enc

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results, res_valid_scores, res_valid_vectors = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        ### save coco results
        img_id_list = [i['image_id'].item() for i in targets]


        for valid_p, valid_s, img_id in zip(res_valid_vectors, res_valid_scores, img_id_list):   #  valid_masks_list,
            # anno
            image_result = generate_coco_ann(valid_p, valid_s, img_id)
            if len(image_result) != 0:
                ann_results.extend(image_result)

        ###
        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)


    dt_file = osp.join(output_dir, 'test_result_{}.json'.format(dataset_name))
    with open(dt_file, 'w') as _out:
        json.dump(ann_results, _out)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if utils.is_main_process():
        print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():   ###
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()   ###
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
    return stats, coco_evaluator


@torch.no_grad()
def inference_vis(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None):
    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False
    model.eval()
    criterion.eval()
    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # for visualize
    from util.visualizer import COCOVisualizer
    from pycocotools.coco import COCO

    COCO_PATH = os.environ.get("EDPOSE_COCO_PATH")
    cocodir = COCO_PATH + '/annotations/person_keypoints_val2017.json'
    coco = COCO(cocodir)
    vslzr = COCOVisualizer(coco)
    _cnt = 0
    for samples, targets in metric_logger.log_every(data_loader, 10, header, logger=logger):
        samples = samples.to(device)
        targets = [{k: to_device(v, device) for k, v in t.items()} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        images = samples.tensors.detach().cpu()

        output_viss = postprocessors['bbox'](outputs, torch.ones_like(orig_target_sizes))
        thersholds = [0.1, 0.13, 0.3, 0.5] # set a thershold
        for _idx, (tgt, output_vis) in enumerate(zip(targets, output_viss)):
            image_id=tgt["image_id"]
            scores = output_vis['scores']
            boxes = box_ops.box_xyxy_to_cxcywh(output_vis['boxes'])
            keypoints = output_vis['keypoints']
            keypoints = keypoint_ops.keypoint_xyzxyz_to_xyxyzz(keypoints)
            for thershold in thersholds:
                select_mask = scores > thershold
                pred_dict = {
                    'boxes': boxes[select_mask],
                    'size': tgt['size'],
                    'image_id': tgt['image_id'],
                    'keypoints': keypoints[select_mask],
                }
                vslzr.visualize(images[_idx], pred_dict, caption=f"{int(image_id)}", savedir=os.path.join(args.output_dir, 'vis'))
    return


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

def get_valid_polygons_from_batch(polys_cls, polys_coord, scores, simplify_threshold=-1):   # masks,
    batch_poly_list = []
    batch_score_list = []
    for i in range(len(polys_cls)):
        polys_cls_per_img, polys_coord_per_img, scores_per_img = polys_cls[i], polys_coord[i], scores[i]   #, masks[i]
        polys_list = []
        scores_list = []
        assert polys_cls_per_img.shape[0] == polys_coord_per_img.shape[0] == scores_per_img.shape[0]
        for ri in range(len(polys_cls_per_img)):
            fg_mask_per_instance = polys_cls_per_img[ri]  # classify valid points
            pred_coord_per_instance = polys_coord_per_img[ri]  # all point coords
            valid_coord_per_instance = pred_coord_per_instance[fg_mask_per_instance]  # get valid point coords
            instance_scores = scores_per_img[ri]

            if len(valid_coord_per_instance) > 0:
                points = valid_coord_per_instance.cpu().numpy().astype(np.float64)
                if len(points) >= 4 and Polygon(points).area >= 20:
                    points = np.concatenate([points, points[0].reshape(1, 2)])
                    if simplify_threshold > 0:
                        points = simplify_polygon(points, thres=simplify_threshold)
                    polys_list.append(points)
                    scores_list.append(instance_scores)

        batch_poly_list.append(polys_list)
        batch_score_list.append(scores_list)

    return batch_poly_list, batch_score_list

def poly_to_bbox(poly):
    """
    input: poly----2D array with points
    """
    lt_x = np.min(poly[:,0])
    lt_y = np.min(poly[:,1])
    w = np.max(poly[:,0]) - lt_x
    h = np.max(poly[:,1]) - lt_y
    return [float(lt_x), float(lt_y), float(w), float(h)]


def generate_coco_ann(polys, scores, labels, img_id):
    sample_ann = []
    for i, polygon in enumerate(polys):
        if polygon.shape[0] < 4:
            continue

        vec_poly = polygon.ravel().tolist()
        poly_bbox = poly_to_bbox(polygon)
        ann_per_building = {
            'image_id': img_id,
            'category_id': int(labels[i]),
            'segmentation': [vec_poly],
            'bbox': poly_bbox,
            'score': float(scores[i]),
        }
        sample_ann.append(ann_per_building)

    return sample_ann

def generate_coco_ann_multi_class(polys, scores, labels, img_id):
    sample_ann = []
    for i, polygon in enumerate(polys):
        if polygon.shape[0] < 2:
            continue

        vec_poly = polygon.ravel().tolist()
        poly_bbox = poly_to_bbox(polygon)
        ann_per_building = {
            'image_id': img_id,
            'category_id': int(labels[i]),
            'segmentation': [vec_poly],
            'bbox': poly_bbox,
            'score': float(scores[i]),
        }
        sample_ann.append(ann_per_building)

    return sample_ann


options = MCSSOptions()
opts = options.parse()

@torch.no_grad()
def evaluate_stru3d(model, postprocessors, args, criterion, dataset_name, data_loader, device):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    quant_result_dict = None
    scene_counter = 0

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        ###
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results, res_valid_scores, res_valid_vectors = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        scene_ids = [x['image_id'].item() for x in targets]
        bs = len(scene_ids)

        # process per scene
        for i in range(bs):
            if dataset_name == 'stru3d':
                if int(scene_ids[i]) in wrong_s3d_annotations_list:
                    continue
                curr_opts = copy.deepcopy(opts)
                curr_opts.scene_id = "scene_0" + str(scene_ids[i])
                curr_data_rw = S3DRW(curr_opts, mode="test")   # online_eval
                evaluator = Evaluator(curr_data_rw, curr_opts)


            room_polys = res_valid_vectors[i]
            room_polys = [np.around(i).astype(np.int32) for i in room_polys]
            # # process per room
            if dataset_name == 'stru3d':
                quant_result_dict_scene = evaluator.evaluate_scene(room_polys=room_polys)

            if quant_result_dict is None:
                quant_result_dict = quant_result_dict_scene
            else:
                for k in quant_result_dict.keys():
                    quant_result_dict[k] += quant_result_dict_scene[k]
            scene_counter += 1

    for k in quant_result_dict.keys():
        quant_result_dict[k] /= float(scene_counter)

    metric_category = ['room', 'corner', 'angles']
    for metric in metric_category:
        prec = quant_result_dict[metric + '_prec']
        rec = quant_result_dict[metric + '_rec']
        f1 = 2 * prec * rec / (prec + rec + 0.001)
        quant_result_dict[metric + '_f1'] = f1

    if 'room_iou' in quant_result_dict_scene:
        metric_logger.update(room_iou=quant_result_dict_scene['room_iou'])

    metric_logger.update(room_prec=quant_result_dict['room_prec'])
    metric_logger.update(room_rec=quant_result_dict['room_rec'])
    metric_logger.update(room_f1=quant_result_dict['room_f1'])
    metric_logger.update(corner_prec=quant_result_dict['corner_prec'])
    metric_logger.update(corner_rec=quant_result_dict['corner_rec'])
    metric_logger.update(corner_f1=quant_result_dict['corner_f1'])
    metric_logger.update(angles_prec=quant_result_dict['angles_prec'])
    metric_logger.update(angles_rec=quant_result_dict['angles_rec'])
    metric_logger.update(angles_f1=quant_result_dict['angles_f1'])


    loss_dict_scaled = {k: v * weight_dict[k]
                        for k, v in loss_dict.items() if k in weight_dict}
    loss_dict_unscaled = {f'{k}_unscaled': v
                          for k, v in loss_dict.items()}
    metric_logger.update(loss=sum(loss_dict_scaled.values()),
                         **loss_dict_scaled,
                         **loss_dict_unscaled)

    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    return stats


@torch.no_grad()
def evaluate_scenecad(model, postprocessors, args, criterion, dataset_name, data_loader, device):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        ###
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        ### save coco results
        poly_coord_list = [item['polys_coord'] for item in results]
        poly_cls_list = [item['polys_cls'] for item in results]
        scene_ids = [x['image_id'].item() for x in targets]
        bs = len(poly_cls_list)

        # process per scene
        gt_p_coord = [item['pt_coord'] for item in targets]
        gt_p_cls = [item['pt_cls'] for item in targets]
        for i in range(bs):
            if dataset_name == 'scenecad':
                gt_polys = [poly_coord.reshape(-1, 2)[poly_cls > 0] for poly_coord, poly_cls in zip(gt_p_coord[i], gt_p_cls[i])]
                gt_polys = [i.cpu().numpy().astype(np.int32) for i in gt_polys]
                # gt_polys = [gt_instances[i].gt_masks.polygons[0][0].reshape(-1, 2).astype(np.int)]
                evaluator = Evaluator_SceneCAD()

            # print("Running Evaluation for scene %s" % scene_ids[i])

            fg_mask_per_scene = poly_cls_list[i]
            pred_corners_per_scene = poly_coord_list[i]

            room_polys = []
            # process per room
            for j in range(fg_mask_per_scene.shape[0]):
                fg_mask_per_room = fg_mask_per_scene[j]
                pred_corners_per_room = pred_corners_per_scene[j]
                pred_corners_per_room = pred_corners_per_room.view(-1,2)
                valid_corners_per_room = pred_corners_per_room[fg_mask_per_room]
                if len(valid_corners_per_room) > 0:
                    corners = valid_corners_per_room.cpu().numpy()
                    corners = np.around(corners).astype(np.int32)

                    # only regular rooms
                    if len(corners) >= 4 and Polygon(corners).area >= 20:
                        corners = np.concatenate([corners, corners[0].reshape(1, 2)])
                        room_polys.append(corners)

            # if dataset_name == 'stru3d':
            #     quant_result_dict_scene = evaluator.evaluate_scene(room_polys=room_polys)

            if dataset_name == 'scenecad':
                  quant_result_dict_scene = evaluator.evaluate_scene(room_polys=room_polys, gt_polys=gt_polys)


            if 'room_iou' in quant_result_dict_scene:
                metric_logger.update(room_iou=quant_result_dict_scene['room_iou'])

            metric_logger.update(room_prec=quant_result_dict_scene['room_prec'])
            metric_logger.update(room_rec=quant_result_dict_scene['room_rec'])
            metric_logger.update(corner_prec=quant_result_dict_scene['corner_prec'])
            metric_logger.update(corner_rec=quant_result_dict_scene['corner_rec'])
            metric_logger.update(angles_prec=quant_result_dict_scene['angles_prec'])
            metric_logger.update(angles_rec=quant_result_dict_scene['angles_rec'])


        loss_dict_scaled = {k: v * weight_dict[k]
                            for k, v in loss_dict.items() if k in weight_dict}
        loss_dict_unscaled = {f'{k}_unscaled': v
                              for k, v in loss_dict.items()}
        metric_logger.update(loss=sum(loss_dict_scaled.values()),
                             **loss_dict_scaled,
                             **loss_dict_unscaled)

    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    return stats

@torch.no_grad()
def evaluate_topo_boundary(model, postprocessors, args, criterion, dataset_name, data_loader, device):
    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    all_res = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        ###
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results, res_valid_scores, res_valid_vectors, res_valid_masks = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)
        ### save coco results
        scene_ids = [x['image_id'].item() for x in targets]
        bs = len(scene_ids)

        # process per img
        for i in range(bs):
            # graph
            road_polys_per_img = res_valid_vectors[i]
            road_polys_per_img = [np.around(i).astype(np.int32) for i in road_polys_per_img]
            graph_per_img = generate_graph_from_polygons(road_polys_per_img)   # dict
            # mask
            road_masks_per_img = res_valid_masks[i]
            # image_id
            target = targets[i]

            res_per_img = {'image_id': target['image_id'].item(), 'graph': graph_per_img, 'mask': road_masks_per_img}
            all_res.append(res_per_img)


        # calculate metrics
        loss_dict_scaled = {k: v * weight_dict[k]
                            for k, v in loss_dict.items() if k in weight_dict}
        loss_dict_unscaled = {f'{k}_unscaled': v
                              for k, v in loss_dict.items()}
        metric_logger.update(loss=sum(loss_dict_scaled.values()),
                             **loss_dict_scaled,
                             **loss_dict_unscaled)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}

    pre_acc, pre_recall, pre_f1 = thr_eval(all_res, args.output_dir, type='test')
    ecm, naive = entropy_conn(all_res, args.output_dir, type='test')
    apls = APLS(all_res, args.output_dir, type='test')
    # latex(baseline_name)

    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    stats['eval_results'] = {'Precision_10': pre_acc[2], 'Recall_10': pre_recall[2], 'F1-score_10': pre_f1[2],
                            'Naive connectivity': naive, 'ECM': ecm, 'APLS': apls}
    print(stats)
    return stats


@torch.no_grad()
def evaluate_wireframe(model, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False,
             args=None, logger=None):
    try:
        need_tgt_for_training = args.use_dn
    except:
        need_tgt_for_training = False

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    id_to_img = {}
    f = open(os.path.join(args.coco_path, "annotations", "lines_val.json"))
    data = json.load(f)
    for d in data['images']:
        id_to_img[d['id']] = d['file_name'].split('.')[0]
    counter = 0

    useCats = True
    # try:
    #     useCats = args.useCats
    # except:
    #     useCats = True
    if not useCats:
        print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))

    _cnt = 0
    output_state_dict = {}  # for debug only
    for samples, targets in metric_logger.log_every(data_loader, 10, header, logger=logger):
        samples = samples.to(device)

        # targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        targets = [{k: to_device(v, device) for k, v in t.items()} for t in targets]

        with torch.cuda.amp.autocast(enabled=args.amp):
            if need_tgt_for_training:
                outputs = model(samples, targets)
            else:
                outputs = model(samples)
            # outputs = model(samples)

            loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict

        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        metric_logger.update(loss=sum(loss_dict_reduced_scaled.values()),
                             **loss_dict_reduced_scaled,
                             **loss_dict_reduced_unscaled)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors['bbox'](outputs, orig_target_sizes)
        # [scores: [100], labels: [100], boxes: [100, 4]] x B

        pred_logits = outputs['pred_logits']
        bz = pred_logits.shape[0]
        # assert bz == 1
        query = pred_logits.shape[1]   # 300

        for i in range(bz):
            rst = results[i]['lines']   # line
            num = len(rst)
            pred_lines = rst.view(num, 2, 2)

            pred_lines = pred_lines.flip([-1])  # this is yxyx format

            h, w = targets[i]['orig_size'].tolist()
            pred_lines[:, :, 0] = pred_lines[:, :, 0] * (128)
            pred_lines[:, :, 0] = pred_lines[:, :, 0] / h
            pred_lines[:, :, 1] = pred_lines[:, :, 1] * (128)
            pred_lines[:, :, 1] = pred_lines[:, :, 1] / w

            score = results[i]['scores'].cpu().numpy()
            line = pred_lines.cpu().numpy()

            score_idx = np.argsort(-score)
            line = line[score_idx]
            score = score[score_idx]

            os.makedirs(args.output_dir + '/benchmark', exist_ok=True)
            if 'data/york_urban' in args.coco_path:
                append_path = '/benchmark/benchmark_york_' + args.backbone
                os.makedirs(args.output_dir + append_path, exist_ok=True)
                checkpoint_path = args.output_dir + append_path + '/{}.npz'
                curr_img_id = targets[i]['image_id'].tolist()[0]
                np.savez(checkpoint_path.format(id_to_img[curr_img_id]), **{'lines': line, 'score': score})
            elif 'data/wireframe' in args.coco_path:
                append_path = '/benchmark/benchmark_val_' + args.backbone
                os.makedirs(args.output_dir + append_path, exist_ok=True)
                checkpoint_path = args.output_dir + append_path + '/{:08d}.npz'
                curr_img_id = targets[i]['image_id'].tolist()[0]
                np.savez(checkpoint_path.format(int(id_to_img[curr_img_id])), **{'lines': line, 'score': score})
            else:
                assert False


    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}

    fscore_list = calculate_fscore(args.output_dir, args.dataset_file, args.backbone, type='york')   # 5, 10, 15
    sAP_list = calculate_sAP(args.output_dir, args.dataset_file, args.backbone, type='york')   # 5, 10, 15
    eval_res = {'sAP_5': sAP_list[0], 'sAP_10': sAP_list[1], 'sAP_15': sAP_list[2],
                'sF_5': fscore_list[0], 'sF_10': fscore_list[1], 'sF_15': fscore_list[2]}
    stats['eval_results'] = eval_res
    print(eval_res)

    return stats

def split_by_labels(segmentation, scores, labels):
    # 初始化存储不同类别的结果
    # 1: Building 2: Road
    split_data = {1: {'segmentation': [], 'scores': [], 'labels': []},
                  2: {'segmentation': [], 'scores': [], 'labels': []}}

    # 遍历所有数据，按照标签分类
    for seg_batch, score_batch, label_batch in zip(segmentation, scores, labels):
        seg_1_per_img, score_1_per_img, label_1_per_img = [], [], []
        seg_2_per_img, score_2_per_img, label_2_per_img = [], [], []

        for seg, score, label in zip(seg_batch, score_batch, label_batch):
            if int(label) == 1:
                seg_1_per_img.append(seg)
                score_1_per_img.append(score)
                label_1_per_img.append(label)
            elif int(label) == 2:
                seg_2_per_img.append(seg)
                score_2_per_img.append(score)
                label_2_per_img.append(label)

        # 只将有数据的分类项加入
        split_data[1]['segmentation'].append(seg_1_per_img)
        split_data[1]['scores'].append(score_1_per_img)
        split_data[1]['labels'].append(label_1_per_img)

        split_data[2]['segmentation'].append(seg_2_per_img)
        split_data[2]['scores'].append(score_2_per_img)
        split_data[2]['labels'].append(label_2_per_img)

    return split_data

@torch.no_grad()
def evaluate_challenge(model, postprocessors, base_ds, args, criterion, data_loader, device):
    dataset_name, output_dir = args.dataset_file, args.output_dir

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    if args.dataset_file == 'challenge':
        from datasets.coco_eval_challenge import CocoEvaluator
        iou_types = tuple(k for k in ('bbox', 'segm') if k in postprocessors.keys())  ###
        coco_evaluator = CocoEvaluator(base_ds, iou_types)  ###

    all_res = []
    coco_ann_results = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        ###
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results, res_valid_scores, res_valid_vectors, res_valid_labels = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        img_id_list = [i['image_id'].item() for i in targets]
        img_size_list = [i['orig_size'] for i in targets]
        bs = len(img_id_list)

        # save coco format results
        for valid_p, valid_s, valid_l, img_id in zip(res_valid_vectors, res_valid_scores, res_valid_labels, img_id_list):   #  valid_masks_list,
            # anno
            image_result = generate_coco_ann_multi_class(valid_p, valid_s, valid_l, img_id)
            if len(image_result) != 0:
                coco_ann_results.extend(image_result)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # calculate metrics
        loss_dict_scaled = {k: v * weight_dict[k]
                            for k, v in loss_dict.items() if k in weight_dict}
        loss_dict_unscaled = {f'{k}_unscaled': v
                              for k, v in loss_dict.items()}
        metric_logger.update(loss=sum(loss_dict_scaled.values()),
                             **loss_dict_scaled,
                             **loss_dict_unscaled)

        # save masks and graph format results
        split_data = split_by_labels(res_valid_vectors, res_valid_scores, res_valid_labels)
        road_res = split_data[2]

        for i in range(bs):
            # graph
            road_polys_per_img = road_res['segmentation'][i]
            road_polys_per_img = [np.around(i).astype(np.int32) for i in road_polys_per_img]
            graph_per_img = generate_graph_from_polygons_multiVec(road_polys_per_img)   # dict
            # mask
            # targets[]
            road_masks_per_img = vec2mask(road_res['segmentation'][i], int(img_size_list[i][0]), int(img_size_list[i][1]))
            # image_id
            target = targets[i]

            res_per_img = {'image_id': target['image_id'].item(), 'graph': graph_per_img, 'mask': road_masks_per_img}
            all_res.append(res_per_img)

        # type = 'val'
        # ann_path = f'./data/challenge/annotations/road_{type}+.json'
        # pre_acc, pre_recall, pre_f1 = thr_eval(all_res, ann_path, args.output_dir)
        # ecm, naive = entropy_conn(all_res, ann_path, args.output_dir)
        # apls = APLS(all_res, ann_path, args.output_dir)
        # e = 0

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if utils.is_main_process():
        print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():   ###
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()   ###
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    # save building result
    dt_file = osp.join(output_dir, 'test_result_{}.json'.format(dataset_name))
    with open(dt_file, 'w') as _out:
        json.dump(coco_ann_results, _out)

    # calculate road result
    type = 'val'
    ann_path = f'./data/challenge/annotations/{type}+.json'
    pre_acc, pre_recall, pre_f1 = thr_eval_multiVec(all_res, ann_path, args.output_dir)
    ecm, naive = entropy_conn_multiVec(all_res, ann_path, args.output_dir)
    apls = APLS_multiVec(all_res, ann_path, args.output_dir)

    stats['eval_results'] = {'Precision_10': pre_acc[2], 'Recall_10': pre_recall[2], 'F1-score_10': pre_f1[2],
                            'Naive connectivity': naive, 'ECM': ecm, 'APLS': apls}

    print(stats['eval_results'])

    return stats, coco_evaluator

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

@torch.no_grad()
def evaluate_multi_vector(model, postprocessors, base_ds, args, criterion, data_loader, device):
    dataset_name, output_dir = args.dataset_file, args.output_dir

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'

    if args.dataset_file == 'multi_vector':
        from datasets.coco_eval_challenge import CocoEvaluator
        iou_types = tuple(k for k in ('bbox', 'segm') if k in postprocessors.keys())  ###
        coco_evaluator = CocoEvaluator(base_ds, iou_types)  ###

    road_all_res = []
    line_all_res = []
    coco_ann_results = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs = model(samples)
        loss_dict = criterion(outputs, targets)
        weight_dict = criterion.weight_dict
        ###
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results, res_valid_scores, res_valid_vectors, res_valid_labels = postprocessors['bbox'](outputs, orig_target_sizes)
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        # save masks and graph format results
        split_data = split_by_labels_3(res_valid_vectors, res_valid_scores, res_valid_labels)
        building_res, road_boundary_res, center_line_res = split_data[1], split_data[2], split_data[3]

        img_id_list = [i['image_id'].item() for i in targets]
        img_size_list = [i['orig_size'] for i in targets]
        bs = len(img_id_list)

        # save coco format results
        for valid_p, valid_s, valid_l, img_id in zip(building_res['segmentation'], building_res['scores'], building_res['labels'], img_id_list):   #  valid_masks_list,
            # anno
            image_result = generate_coco_ann(valid_p, valid_s, valid_l, img_id)
            if len(image_result) != 0:
                coco_ann_results.extend(image_result)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # calculate metrics
        loss_dict_scaled = {k: v * weight_dict[k]
                            for k, v in loss_dict.items() if k in weight_dict}
        loss_dict_unscaled = {f'{k}_unscaled': v
                              for k, v in loss_dict.items()}
        metric_logger.update(loss=sum(loss_dict_scaled.values()),
                             **loss_dict_scaled,
                             **loss_dict_unscaled)


        for i in range(bs):
            #--------------------------------------------graph--------------------------------------
            # road
            road_polys_per_img = road_boundary_res['segmentation'][i]
            road_polys_per_img = [np.around(i).astype(np.int32) for i in road_polys_per_img]
            road_graph_per_img = generate_graph_from_polygons_multiVec(road_polys_per_img)   # dict
            # center line
            line_polys_per_img = center_line_res['segmentation'][i]
            line_polys_per_img = [np.around(i).astype(np.int32) for i in line_polys_per_img]
            line_graph_per_img = generate_graph_from_polygons_multiVec(line_polys_per_img)   # dict

            #---------------------------------------------mask---------------------------------------
            road_masks_per_img = vec2mask(road_boundary_res['segmentation'][i], int(img_size_list[i][0]), int(img_size_list[i][1]))
            line_masks_per_img = vec2mask(center_line_res['segmentation'][i], int(img_size_list[i][0]), int(img_size_list[i][1]))

            # image_id
            target = targets[i]

            road_res_per_img = {'image_id': target['image_id'].item(), 'graph': road_graph_per_img, 'mask': road_masks_per_img}
            line_res_per_img = {'image_id': target['image_id'].item(), 'graph': line_graph_per_img, 'mask': line_masks_per_img}

            road_all_res.append(road_res_per_img)
            line_all_res.append(line_res_per_img)

        # type = 'val'
        # ann_path = f'./data/challenge/annotations/road_{type}+.json'
        # pre_acc, pre_recall, pre_f1 = thr_eval(all_res, ann_path, args.output_dir)
        # ecm, naive = entropy_conn(all_res, ann_path, args.output_dir)
        # apls = APLS(all_res, ann_path, args.output_dir)
        # e = 0

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    if utils.is_main_process():
        print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():   ###
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()   ###
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    # save building result
    dt_file = osp.join(output_dir, 'test_result_{}.json'.format(dataset_name))
    with open(dt_file, 'w') as _out:
        json.dump(coco_ann_results, _out)

    # calculate road result
    type = 'val'
    ann_path = f'./data/multi_vector/annotations/{type}.json'
    #--------------------------------------------------------EVAL_ROAD-----------------------------------------------------------
    pre_acc, pre_recall, pre_f1 = thr_eval_multiVec(road_all_res, ann_path, args.output_dir, cat_id=2)
    ecm, naive = entropy_conn_multiVec(road_all_res, ann_path, args.output_dir, cat_id=2)
    apls = APLS_multiVec(road_all_res, ann_path, args.output_dir, cat_id=2)

    stats['Road_eval_results'] = {'Road_Precision_10': pre_acc[2], 'Road_Recall_10': pre_recall[2], 'Road_F1-score_10': pre_f1[2],
                            'Road_Naive connectivity': naive, 'Road_ECM': ecm, 'Road_APLS': apls}

    print(stats['Road_eval_results'])
    #--------------------------------------------------------EVAL_CENTER_LINE----------------------------------------------------
    pre_acc, pre_recall, pre_f1 = thr_eval_multiVec(line_all_res, ann_path, args.output_dir, cat_id=3)
    ecm, naive = entropy_conn_multiVec(line_all_res, ann_path, args.output_dir, cat_id=3)
    apls = APLS_multiVec(line_all_res, ann_path, args.output_dir, cat_id=3)

    stats['Line_eval_results'] = {'Line_Precision_10': pre_acc[2], 'Line_Recall_10': pre_recall[2], 'Line_F1-score_10': pre_f1[2],
                            'Line_Naive connectivity': naive, 'Line_ECM': ecm, 'Line_APLS': apls}

    print(stats['Line_eval_results'])

    return stats, coco_evaluator



