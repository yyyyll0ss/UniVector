import json
import random
import numpy as np
from pycocotools.coco import COCO
from pycocotools import mask as maskUtils
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import cv2
import os.path as osp
from tqdm import tqdm
import os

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

def distance(point1, point2):
    return np.linalg.norm(point1 - point2)


def fix_polyline(polyline):
    if polyline.shape[0] < 4:  # 至少需要4个点才能进行判断
        return polyline

    # 计算中间80%的点之间的距离均值
    start_index = polyline.shape[0] // 10
    end_index = polyline.shape[0] * 9 // 10
    distances = np.array([distance(polyline[i], polyline[i + 1]) for i in range(start_index, end_index - 1)])

    # 计算均值
    average_distance = np.mean(distances)

    # 判断第二个点与其前后两个点之间的距离
    if (distance(polyline[1], polyline[0]) > average_distance) or (
            distance(polyline[1], polyline[2]) > average_distance):
        # 移动第二个点到最后一位
        polyline = np.insert(polyline, polyline.shape[0], polyline[1], axis=0)  # 插入第二个点到最后
        polyline = np.delete(polyline, 1, axis=0)  # 删除原来的第二个点

    return polyline

# 读取COCO格式的JSON文件
def load_coco_annotations(json_path, image_dir, save_dir, type='polygon'):
    colormap = {1: (0.518, 0.922, 1.0),
                2: (0.929, 0.678, 0.737),
                3: (0.984, 0.529, 0.220),
                'point': (1.0, 0.862, 0.137)}

    # 初始化COCO对象
    coco = COCO(json_path)

    # 获取图像ID列表
    image_ids = coco.getImgIds()

    # 逐张读取图像并绘制分割结果
    for img_id in tqdm(image_ids[:]):
        # 获取图像信息
        img_info = coco.loadImgs(img_id)[0]
        img_path = f"{image_dir}/{img_info['file_name']}"
        image = Image.open(img_path).convert("RGB")

        #image = image.transpose(Image.ROTATE_270)  # 顺时针旋转90度
        #draw = ImageDraw.Draw(image)

        plt.axis('off')
        plt.imshow(image)
        # color = colormap[type]

        # 获取该图像的所有标注
        annotation_ids = coco.getAnnIds(imgIds=img_id)
        annotations = coco.loadAnns(annotation_ids)

        for ann in annotations:
            # 绘制segmentation (开放的polyline)
            if 'segmentation' in ann:
                cat = ann['category_id']
                color = colormap[cat]
                for seg in ann['segmentation']:
                    seg_c = ensure_counterclockwise(seg)
                    polygon = np.array(seg_c).reshape(-1, 2)
                    # 判断是否闭合（即第一个点和最后一个点相同）
                    if (polygon[0, 0] == polygon[-1, 0] and polygon[0, 1] == polygon[-1, 1]):
                        # 绘制为闭合的Polygon
                        plt.plot(polygon[:, 0], polygon[:, 1], color=color, marker='.', linewidth=2,
                                 markersize=4, markerfacecolor=color, markeredgecolor=color)
                    else:
                        # 绘制为Polyline
                        plt.plot(polygon[:, 0], polygon[:, 1], color=color, marker='.', linewidth=2,
                                 markersize=4, markerfacecolor=color, markeredgecolor=color)
                        # plt.plot(polygon[:, 0], polygon[:, 1], color='darkorange', marker='.', linewidth=2,
                        #          markersize=4, markerfacecolor='#33FFFF', markeredgecolor='#33FFFF')
        impath = osp.join(save_dir, 'viz')
        if not osp.exists(impath):
            os.makedirs(impath)
        impath = osp.join(impath, img_info['file_name'])  # .replace('jpeg', 'pdf')
        plt.savefig(impath, bbox_inches='tight', pad_inches=0.0, dpi=400)
        plt.clf()




# 使用示例
json_path = r"./data/multi_vector/annotations/val.json"
image_dir = r"./data/multi_vector/val"  # 图像文件夹路径
save_dir = r'./gt_vis/multi-Vector'
type = 'line_segment'
load_coco_annotations(json_path, image_dir, save_dir, type)
