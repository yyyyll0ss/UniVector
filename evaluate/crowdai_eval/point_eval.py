import argparse

from pycocotools.coco import COCO
import json
import numpy as np
from scipy.spatial.distance import cdist


def load_coco_json(file_path):
    """
    使用pycocotools加载COCO格式的json文件
    """
    coco = COCO(file_path)
    return coco


def get_segmentation_points(annotations):
    """
    从COCO注释中获取所有分割点
    - annotations: COCO注释中的一个分割注释项
    - 返回：转换为点的坐标列表
    """
    segmentation = annotations['segmentation']
    points = []
    for seg in segmentation:
        # 将每个分割部分的点展开
        points.extend(zip(seg[::2], seg[1::2]))  # 将x和y坐标分开组合
    return np.array(points)


def calculate_accuracy_and_recall(true_points, pred_points, threshold):
    """
    计算给定阈值下的准确率和召回率
    - true_points: 真值的分割点列表
    - pred_points: 预测的分割点列表
    - threshold: 距离阈值
    """
    # 计算预测点和真值点之间的距离
    distances = cdist(pred_points, true_points)

    # 对每个预测点，找到距离最近的真值点
    closest_distances = np.min(distances, axis=1)

    # 正样本条件：距离小于阈值
    tp = np.sum(closest_distances < threshold)  # 真阳性
    fp = len(pred_points) - tp  # 假阳性
    fn = len(true_points) - tp  # 假阴性

    # 计算准确率和召回率
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    return precision, recall


def process_image_annotations(true_coco, pred_coco, img_id, thresholds):
    """
    处理每张图像的标注，计算准确率和召回率
    - true_coco: COCO格式的真值COCO对象
    - pred_coco: COCO格式的预测COCO对象
    - img_id: 图像ID
    - thresholds: 距离阈值列表
    """
    true_anns = true_coco.loadAnns(true_coco.getAnnIds(imgIds=[img_id]))  # 获取真值的所有注释
    pred_anns = pred_coco.loadAnns(pred_coco.getAnnIds(imgIds=[img_id]))  # 获取预测的所有注释

    # 如果预测中的点数为0，直接计0
    if len(pred_anns) == 0:
        metrics = {threshold: {'precision': 0, 'recall': 0} for threshold in thresholds}

    else:
        true_points = np.concatenate([get_segmentation_points(ann) for ann in true_anns], axis=0)  # 获取所有真值点
        pred_points = np.concatenate([get_segmentation_points(ann) for ann in pred_anns], axis=0)  # 获取所有预测点

        # 对每个阈值，计算准确率和召回率
        metrics = {}
        for threshold in thresholds:
            precision, recall = calculate_accuracy_and_recall(true_points, pred_points, threshold)
            metrics[threshold] = {'precision': precision, 'recall': recall}

    return metrics


def calculate_average_metrics(true_coco, pred_coco, thresholds=[1, 2, 3, 4, 5]):
    """
    计算所有图像的平均准确率和召回率
    - true_file: COCO格式的真值标注文件路径
    - pred_file: COCO格式的预测标注文件路径
    - thresholds: 距离阈值列表
    """

    img_ids = true_coco.getImgIds()  # 获取所有图像的ID
    total_precision = {threshold: 0 for threshold in thresholds}
    total_recall = {threshold: 0 for threshold in thresholds}
    num_images = len(img_ids)

    # 计算每张图像的准确率和召回率
    for img_id in img_ids:
        image_metrics = process_image_annotations(true_coco, pred_coco, img_id, thresholds)

        for threshold in thresholds:
            total_precision[threshold] += image_metrics[threshold]['precision']
            total_recall[threshold] += image_metrics[threshold]['recall']

    # 计算平均值
    avg_precision = {threshold: total_precision[threshold] / num_images for threshold in thresholds}
    avg_recall = {threshold: total_recall[threshold] / num_images for threshold in thresholds}

    return avg_precision, avg_recall



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-file", default="./data/crowdai/annotations/val-small+++.json")
    # parser.add_argument("--dt-file", default="./output/uvm_v2_r50_1224/test_result_crowdai.json")
    parser.add_argument("--dt-file", default="./outputs/crowdai-small_hrnet48_0724/crowdai_test_small.json")
    args = parser.parse_args()

    gt_file = args.gt_file
    dt_file = args.dt_file

    true_annotations = load_coco_json(gt_file)
    pred_annotations = true_annotations.loadRes(dt_file)

    # 计算并打印每个阈值下的平均准确率和召回率
    precision, recall = calculate_average_metrics(true_annotations, pred_annotations)
    pre_list = [p for p in precision.values()]
    avg_pre = sum(pre_list) / len(pre_list)
    rec_list = [r for r in recall.values()]
    avg_rec = sum(rec_list) / len(rec_list)
    print("Precision:", precision)
    print("Recall:", recall)
    print("Average Precision:", avg_pre)
    print("Average Recall:", avg_rec)
    # print('polis:', polis)

