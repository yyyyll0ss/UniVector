#!/usr/bin/env python3
"""Evaluate sAP5, sAP10, sAP15 for LCNN
Usage:
    eval-sAP.py <path>...
    eval-sAP.py (-h | --help )

Examples:
    python eval-sAP.py logs/*/npz/000*

Arguments:
    <path>                           One or more directories from train.py

Options:
   -h --help                         Show this screen.
"""

import os
import sys
import glob
import os.path as osp

import numpy as np
import scipy.io
import matplotlib as mpl
import matplotlib.pyplot as plt
# from docopt import docopt

# import lcnn.utils
# import lcnn.metric

# GT_val = "./data/wireframe/val_npz/*.npz"
# GT_train = "./data/wireframe/train_npz/*_0_label.npz"

def msTPFP(line_pred, line_gt, threshold):
    diff = ((line_pred[:, None, :, None] - line_gt[:, None]) ** 2).sum(-1)
    diff = np.minimum(
        diff[:, :, 0, 0] + diff[:, :, 1, 1], diff[:, :, 0, 1] + diff[:, :, 1, 0]
    )
    choice = np.argmin(diff, 1)
    dist = np.min(diff, 1)
    hit = np.zeros(len(line_gt), np.bool)
    tp = np.zeros(len(line_pred), np.float)
    fp = np.zeros(len(line_pred), np.float)
    for i in range(len(line_pred)):
        if dist[i] < threshold and not hit[choice[i]]:
            hit[choice[i]] = True
            tp[i] = 1
        else:
            fp[i] = 1
    return tp, fp

def ap(tp, fp):
    recall = tp
    precision = tp / np.maximum(tp + fp, 1e-9)

    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))

    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    i = np.where(recall[1:] != recall[:-1])[0]
    return np.sum((recall[i + 1] - recall[i]) * precision[i + 1])

def line_score(path, threshold=5, GT_train='', GT_val=''):
    preds = sorted(glob.glob(path))

    if path.split('/')[-2].split('_')[1] == 'train':
        gts = sorted(glob.glob(GT_train))
        gts = gts[:501]
    else:
        gts = sorted(glob.glob(GT_val))

    n_gt = 0
    lcnn_tp, lcnn_fp, lcnn_scores = [], [], []
    for pred_name, gt_name in zip(preds, gts):
        with np.load(pred_name) as fpred:
            lcnn_line = fpred["lines"][:, :, :2]
            lcnn_score = fpred["score"]
        with np.load(gt_name) as fgt:
            gt_line = fgt["lpos"][:, :, :2]
        n_gt += len(gt_line)

        for i in range(len(lcnn_line)):
            if i > 0 and (lcnn_line[i] == lcnn_line[0]).all():
                lcnn_line = lcnn_line[:i]
                lcnn_score = lcnn_score[:i]
                break

        tp, fp = msTPFP(lcnn_line, gt_line, threshold)
        lcnn_tp.append(tp)
        lcnn_fp.append(fp)
        lcnn_scores.append(lcnn_score)

    lcnn_tp = np.concatenate(lcnn_tp)
    lcnn_fp = np.concatenate(lcnn_fp)
    lcnn_scores = np.concatenate(lcnn_scores)
    lcnn_index = np.argsort(-lcnn_scores)
    lcnn_tp = np.cumsum(lcnn_tp[lcnn_index]) / n_gt
    lcnn_fp = np.cumsum(lcnn_fp[lcnn_index]) / n_gt

    return ap(lcnn_tp, lcnn_fp)

def calculate_sAP(out_dir, dataset, backbone, type='val'):
    res_path = f'./{out_dir}/benchmark/benchmark_{type}_{backbone}'
    GT_val = f"./data/{dataset}/val_npz/*.npz"
    GT_train = f"./data/{dataset}/train_npz/*_0_label.npz"
    def work(path):
        print(f"Working on {path}")
        return [100 * line_score(f"{path}/*.npz", t, GT_train, GT_val) for t in [5, 10, 15]]

    results = work(res_path)
    return results


# if __name__ == "__main__":
    # args = docopt(__doc__)
    # res_path = r'./output/uvm_v2_r50_wireframe_1215/benchmark/benchmark_val_resnet50'
    # def work(path):
    #     print(f"Working on {path}")
    #     return [100 * line_score(f"{path}/*.npz", t) for t in [5, 10, 15]]
    # results = work(res_path)
    # print(results)

    # dirs = sorted(sum([glob.glob(p) for p in res_path], []))   # args["<path>"]
    # results = lcnn.utils.parmap(work, dirs)


    # for d, msAP in zip(dirs, results):
    #     print(f"{d}: {msAP[0]:2.1f} {msAP[1]:2.1f} {msAP[2]:2.1f}")
