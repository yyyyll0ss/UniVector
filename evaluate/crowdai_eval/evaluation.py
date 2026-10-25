import argparse

from multiprocess import Pool
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from boundary_iou.coco_instance_api.coco import COCO as BCOCO
from boundary_iou.coco_instance_api.cocoeval import COCOeval as BCOCOeval
from models.edpose.polygon_metrics.polis import PolisEval
from models.edpose.polygon_metrics.angle_eval import ContourEval
from models.edpose.polygon_metrics.cIoU import compute_IoU_cIoU

def coco_eval(annFile, resFile):
    type=1
    annType = ['bbox', 'segm']
    print('Running demo for *%s* results.' % (annType[type]))

    cocoGt = COCO(annFile)
    cocoDt = cocoGt.loadRes(resFile)

    # dt_imgids = cocoDt.getImgIds()
    imgIds = cocoGt.getImgIds()
    imgIds = imgIds[:]

    cocoEval = COCOeval(cocoGt, cocoDt, annType[type])
    cocoEval.params.imgIds = imgIds
    cocoEval.params.catIds = [1]
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    return cocoEval.stats, cocoEval.stats[0]

def boundary_eval(annFile, resFile):
    dilation_ratio = 0.02   # default settings 0.02
    cocoGt = BCOCO(annFile, get_boundary=True, dilation_ratio=dilation_ratio)
    cocoDt = cocoGt.loadRes(resFile)
    cocoEval = BCOCOeval(cocoGt, cocoDt, iouType="boundary", dilation_ratio=dilation_ratio)
    cocoEval.params.catIds = [1]
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()
    return cocoEval.stats[0]

def polis_eval(annFile, resFile):
    gt_coco = COCO(annFile)
    dt_coco = gt_coco.loadRes(resFile)
    polisEval = PolisEval(gt_coco, dt_coco)
    polis = polisEval.evaluate()
    return polis

def max_angle_error_eval(annFile, resFile):
    gt_coco = COCO(annFile)
    dt_coco = gt_coco.loadRes(resFile)
    contour_eval = ContourEval(gt_coco, dt_coco)
    pool = Pool(processes=20)
    max_angle_diffs = contour_eval.evaluate(pool=pool)
    # print('Mean max tangent angle error(MTA): ', max_angle_diffs.mean())
    return max_angle_diffs.mean()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt-file", default="./data/multi_vector/annotations/val_building.json")
    parser.add_argument("--dt-file", default="./output/uvm_v2_r50_multi_vector_0312_1/test_result_multi_vector.json")
    parser.add_argument("--eval-type", default="coco_iou", choices=["coco_iou", "boundary_iou", "polis", "angle", "ciou"])
    args = parser.parse_args()

    eval_type = args.eval_type
    gt_file = args.gt_file
    dt_file = args.dt_file

    _, map = coco_eval(gt_file, dt_file)
    b_map = boundary_eval(gt_file, dt_file)
    IoU, CIoU = compute_IoU_cIoU(dt_file, gt_file)
    polis = polis_eval(gt_file, dt_file)
    mta = max_angle_error_eval(gt_file, dt_file)

    print('coco_map:', map)
    print('boundary_map:', b_map)
    print('IoU:', IoU, 'CIOU:', CIoU)
    print('polis:', polis)
    print('MTA:', mta)
