import json
from pycocotools.coco import COCO


def filter_coco_dataset(input_json, output_json, target_cat_id=1):
    """
    保留 COCO 数据集中指定类别的图像和标注
    :param input_json:  输入 COCO 数据集路径（如 instances_train2017.json）
    :param output_json: 输出 JSON 文件路径（如 filtered_instances_train2017.json）
    :param target_cat_id: 需要保留的类别 ID（默认为1）
    """
    # 加载原始数据集
    coco = COCO(input_json)

    # 获取目标类别的所有标注
    ann_ids = coco.getAnnIds(catIds=[target_cat_id])
    target_anns = coco.loadAnns(ann_ids)

    # 获取相关图像ID（去重）
    image_ids = list(set([ann['image_id'] for ann in target_anns]))
    target_images = coco.loadImgs(image_ids)

    # 构建新的数据集结构
    new_dataset = {
        "info": coco.dataset.get("info", {}),
        "licenses": coco.dataset.get("licenses", []),
        "categories": [cat for cat in coco.dataset['categories'] if cat['id'] == target_cat_id],
        "images": target_images,
        "annotations": target_anns
    }

    # 保存到新文件
    with open(output_json, 'w') as f:
        json.dump(new_dataset, f)

    print(f"已生成新数据集：{output_json}")
    print(f"保留图像数量：{len(target_images)}")
    print(f"保留标注数量：{len(target_anns)}")


# 使用示例
if __name__ == "__main__":
    filter_coco_dataset(
        input_json="./data/multi_vector/annotations/train.json",
        output_json="./data/multi_vector/annotations/train_building.json",
        target_cat_id=1
    )