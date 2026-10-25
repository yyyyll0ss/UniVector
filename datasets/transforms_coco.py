import random, os
import PIL
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F

from util.box_ops import box_xyxy_to_cxcywh
from util.misc import interpolate
import math


def crop(image, target, region):
    cropped_image = F.crop(image, *region)

    target = target.copy()
    i, j, h, w = region

    target["size"] = torch.tensor([h, w])

    fields = ["labels", "area", "iscrowd", "keypoints"]

    if "boxes" in target:
        boxes = target["boxes"]
        max_size = torch.as_tensor([w, h], dtype=torch.float32)
        cropped_boxes = boxes - torch.as_tensor([j, i, j, i])
        cropped_boxes = torch.min(cropped_boxes.reshape(-1, 2, 2), max_size)
        cropped_boxes = cropped_boxes.clamp(min=0)
        area = (cropped_boxes[:, 1, :] - cropped_boxes[:, 0, :]).prod(dim=1)
        target["boxes"] = cropped_boxes.reshape(-1, 4)
        target["area"] = area
        fields.append("boxes")

    if "boxes" in target or "masks" in target:
        if "boxes" in target:
            cropped_boxes = target['boxes'].reshape(-1, 2, 2)
            keep = torch.all(cropped_boxes[:, 1, :] > cropped_boxes[:, 0, :], dim=1)
        else:
            keep = target['masks'].flatten(1).any(1)

        for field in fields:
            target[field] = target[field][keep]

    if "keypoints" in target:
        max_size = torch.as_tensor([w, h], dtype=torch.float32)
        keypoints = target["keypoints"]
        cropped_keypoints = keypoints.view(-1, 3)[:,:2] - torch.as_tensor([j, i])
        cropped_keypoints = torch.min(cropped_keypoints, max_size)
        cropped_keypoints = cropped_keypoints.clamp(min=0)
        cropped_keypoints = torch.cat([cropped_keypoints, keypoints.view(-1, 3)[:,2].unsqueeze(1)], dim=1)
        target["keypoints"] = cropped_keypoints.view(target["keypoints"].shape[0], 17, 3)

    return cropped_image, target


def hflip(image, target):
    flipped_image = F.hflip(image)

    w, h = image.size

    target = target.copy()
    if "boxes" in target:
        boxes = target["boxes"]
        boxes = boxes[:, [2, 1, 0, 3]] * torch.as_tensor([-1, 1, -1, 1]) + torch.as_tensor([w, 0, w, 0])
        target["boxes"] = boxes

    if "keypoints" in target:
        flip_pairs = [[1, 2], [3, 4], [5, 6], [7, 8],
                           [9, 10], [11, 12], [13, 14], [15, 16]]
        keypoints = target["keypoints"]
        keypoints[:,:,0] = w - keypoints[:,:, 0]-1
        for pair in flip_pairs:
            keypoints[:,pair[0], :], keypoints[:,pair[1], :] = keypoints[:,pair[1], :], keypoints[:,pair[0], :].clone()
        target["keypoints"] = keypoints

    if "masks" in target:
        target['masks'] = target['masks'].flip(-1)

    # Flip pt_coord
    if "pt_coord" in target:
        pt_coord = target["pt_coord"]
        flipped_pt_coord = pt_coord.clone()
        flipped_pt_coord[:, 0::2] = w - pt_coord[:, 0::2] - 1
        target["pt_coord"] = flipped_pt_coord

    return flipped_image, target


def vflip(image, target):
    flipped_image = F.vflip(image)

    w, h = image.size

    target = target.copy()

    # Flip boxes
    if "boxes" in target:
        boxes = target["boxes"]
        boxes = boxes[:, [0, 3, 2, 1]] * torch.as_tensor([1, -1, 1, -1]) + torch.as_tensor([0, h, 0, h])
        target["boxes"] = boxes

    # Flip keypoints
    if "keypoints" in target:
        flip_pairs = [[1, 2], [3, 4], [5, 6], [7, 8],
                      [9, 10], [11, 12], [13, 14], [15, 16]]
        keypoints = target["keypoints"]
        keypoints[:, :, 1] = h - keypoints[:, :, 1] - 1
        for pair in flip_pairs:
            keypoints[:, pair[0], :], keypoints[:, pair[1], :] = keypoints[:, pair[1], :], keypoints[:, pair[0],
                                                                                           :].clone()
        target["keypoints"] = keypoints

    # Flip masks
    if "masks" in target:
        target["masks"] = target["masks"].flip(-2)

    # Flip pt_coord
    if "pt_coord" in target:
        pt_coord = target["pt_coord"]
        flipped_pt_coord = pt_coord.clone()
        flipped_pt_coord[:, 1::2] = h - pt_coord[:, 1::2] - 1
        target["pt_coord"] = flipped_pt_coord

    return flipped_image, target


def random_rotate(image, target, angles):
    # 从指定的角度列表中随机选择一个旋转角度
    angle = random.choice(angles)
    # print(f"Rotation angle for image and target: {angle}")

    # 旋转图像（逆时针）
    rotated_image = F.rotate(image, -angle)
    w, h = image.size
    target = target.copy()

    radians = torch.tensor(math.radians(angle))
    # 旋转边界框
    if "boxes" in target:
        boxes = target["boxes"]
        rotated_boxes = boxes.clone()

        # 逐个点旋转边界框的四个角
        for i in range(0, boxes.shape[1], 2):
            x, y = boxes[:, i], boxes[:, i + 1]
            # 逆时针旋转 pt_coord
            new_x = (x - w / 2) * torch.cos(radians) - (y - h / 2) * torch.sin(radians) + w / 2
            new_y = (x - w / 2) * torch.sin(radians) + (y - h / 2) * torch.cos(radians) + h / 2
            rotated_boxes[:, i] = new_x
            rotated_boxes[:, i + 1] = new_y

        # 修复旋转后的boxes，确保x2 >= x1 和 y2 >= y1
        new_rotated_boxes = rotated_boxes.clone()
        new_rotated_boxes[:, 0] = torch.min(rotated_boxes[:, 0::2], dim=1)[0]
        new_rotated_boxes[:, 1] = torch.min(rotated_boxes[:, 1::2], dim=1)[0]
        new_rotated_boxes[:, 2] = torch.max(rotated_boxes[:, 0::2], dim=1)[0]
        new_rotated_boxes[:, 3] = torch.max(rotated_boxes[:, 1::2], dim=1)[0]

        target["boxes"] = new_rotated_boxes

    # 确保旋转后的box仍满足后一个点大于前一个点的条件
    assert (new_rotated_boxes[:, 2:] >= rotated_boxes[:, :2]).all()

    # 旋转关键点
    if "keypoints" in target:
        keypoints = target["keypoints"]
        for i in range(keypoints.shape[0]):
            for j in range(keypoints.shape[1]):
                x, y = keypoints[i, j, :2]
                # 逆时针旋转关键点坐标
                new_x = (x - w / 2) * torch.cos(radians) - (y - h / 2) * torch.sin(radians) + w / 2
                new_y = (x - w / 2) * torch.sin(radians) + (y - h / 2) * torch.cos(radians) + h / 2
                keypoints[i, j, 0] = new_x
                keypoints[i, j, 1] = new_y
        target["keypoints"] = keypoints

    # 旋转 pt_coord
    if "pt_coord" in target:
        pt_coord = target["pt_coord"]
        rotated_pt_coord = pt_coord.clone()
        for i in range(0, pt_coord.shape[1], 2):
            x, y = pt_coord[:, i], pt_coord[:, i + 1]
            # 逆时针旋转 pt_coord
            new_x = (x - w / 2) * torch.cos(radians) - (y - h / 2) * torch.sin(radians) + w / 2
            new_y = (x - w / 2) * torch.sin(radians) + (y - h / 2) * torch.cos(radians) + h / 2
            rotated_pt_coord[:, i] = new_x
            rotated_pt_coord[:, i + 1] = new_y
        target["pt_coord"] = rotated_pt_coord

    # 旋转 mask
    if "masks" in target:
        target["masks"] = F.rotate(target["masks"], -angle)

    return rotated_image, target

def resize(image, target, size, max_size=None):
    def get_size_with_aspect_ratio(image_size, size, max_size=None):
        w, h = image_size
        if max_size is not None:
            min_original_size = float(min((w, h)))
            max_original_size = float(max((w, h)))
            if max_original_size / min_original_size * size > max_size:
                size = int(round(max_size * min_original_size / max_original_size))

        if (w <= h and w == size) or (h <= w and h == size):
            return (h, w)

        if w < h:
            ow = size
            oh = int(size * h / w)
        else:
            oh = size
            ow = int(size * w / h)

        return (oh, ow)

    def get_size(image_size, size, max_size=None):
        if isinstance(size, (list, tuple)):
            return size[::-1]
        else:
            return get_size_with_aspect_ratio(image_size, size, max_size)

    size = get_size(image.size, size, max_size)
    rescaled_image = F.resize(image, size)

    if target is None:
        return rescaled_image, None

    ratios = tuple(float(s) / float(s_orig) for s, s_orig in zip(rescaled_image.size, image.size))
    ratio_width, ratio_height = ratios

    target = target.copy()
    if "boxes" in target:
        boxes = target["boxes"]
        scaled_boxes = boxes * torch.as_tensor([ratio_width, ratio_height, ratio_width, ratio_height])
        target["boxes"] = scaled_boxes

    if "area" in target:
        area = target["area"]
        scaled_area = area * (ratio_width * ratio_height)
        target["area"] = scaled_area

    if "keypoints" in target:
        keypoints = target["keypoints"]
        scaled_keypoints = keypoints * torch.as_tensor([ratio_width, ratio_height, 1])
        target["keypoints"] = scaled_keypoints

    if "pt_coord" in target:
        pt_coord = target["pt_coord"]
        num = pt_coord.size(0)
        pt_coord = pt_coord.view(num, -1, 2)
        scaled_pt_coord = pt_coord * torch.as_tensor([ratio_width, ratio_height])
        target["pt_coord"] = scaled_pt_coord.view(num, -1)

    h, w = size
    target["size"] = torch.tensor([h, w])

    if "masks" in target:
        target['masks'] = interpolate(
            target['masks'][:, None].float(), size, mode="nearest")[:, 0] > 0.5

    return rescaled_image, target


def pad(image, target, padding):
    padded_image = F.pad(image, (0, 0, padding[0], padding[1]))
    if target is None:
        return padded_image, None
    target = target.copy()
    target["size"] = torch.tensor(padded_image.size[::-1])
    if "masks" in target:
        target['masks'] = torch.nn.functional.pad(target['masks'], (0, padding[0], 0, padding[1]))
    return padded_image, target


class ResizeDebug(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, img, target):
        return resize(img, target, self.size)


class RandomCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, img, target):
        region = T.RandomCrop.get_params(img, self.size)
        return crop(img, target, region)


class RandomSizeCrop(object):
    def __init__(self, min_size: int, max_size: int):
        self.min_size = min_size
        self.max_size = max_size

    def __call__(self, img: PIL.Image.Image, target: dict):
        w = random.randint(self.min_size, min(img.width, self.max_size))
        h = random.randint(self.min_size, min(img.height, self.max_size))
        region = T.RandomCrop.get_params(img, [h, w])
        return crop(img, target, region)


class CenterCrop(object):
    def __init__(self, size):
        self.size = size

    def __call__(self, img, target):
        image_width, image_height = img.size
        crop_height, crop_width = self.size
        crop_top = int(round((image_height - crop_height) / 2.))
        crop_left = int(round((image_width - crop_width) / 2.))
        return crop(img, target, (crop_top, crop_left, crop_height, crop_width))


class RandomHorizontalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return hflip(img, target)
        return img, target

class RandomVerticalFlip(object):
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return vflip(img, target)
        return img, target

class RandomRotation(object):
    def __init__(self, r=[0.0, 90.0, 180.0, 270.0]):
        self.r = r   # clockwise rotation

    def __call__(self, img, target):
        return random_rotate(img, target, self.r)


class RandomResize(object):
    def __init__(self, sizes, max_size=None):
        assert isinstance(sizes, (list, tuple))
        self.sizes = sizes
        self.max_size = max_size

    def __call__(self, img, target=None):
        size = random.choice(self.sizes)
        return resize(img, target, size, self.max_size)


class RandomPad(object):
    def __init__(self, max_pad):
        self.max_pad = max_pad

    def __call__(self, img, target):
        pad_x = random.randint(0, self.max_pad)
        pad_y = random.randint(0, self.max_pad)
        return pad(img, target, (pad_x, pad_y))


class RandomSelect(object):
    """
    Randomly selects between transforms1 and transforms2,
    with probability p for transforms1 and (1 - p) for transforms2
    """
    def __init__(self, transforms1, transforms2, p=0.5):
        self.transforms1 = transforms1
        self.transforms2 = transforms2
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return self.transforms1(img, target)
        return self.transforms2(img, target)


class ToTensor(object):
    def __call__(self, img, target):
        return F.to_tensor(img), target


class RandomErasing(object):

    def __init__(self, *args, **kwargs):
        self.eraser = T.RandomErasing(*args, **kwargs)

    def __call__(self, img, target):
        return self.eraser(img), target


class Normalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target=None):
        # image = F.normalize(image, mean=self.mean, std=self.std)

        # 如果是单通道图像，只除以 255
        if image.shape[0] == 1:
            image = image / 255.0
        else:
            # 否则进行标准化
            image = F.normalize(image, mean=self.mean, std=self.std)

        if target is None:
            return image, None
        target = target.copy()
        h, w = image.shape[-2:]
        if "boxes" in target:
            boxes = target["boxes"]
            assert (boxes[:, 2:] >= boxes[:, :2]).all()
            boxes = box_xyxy_to_cxcywh(boxes)
            boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32)
            target["boxes"] = boxes

        if "area" in target:
            area = target["area"]
            area = area / (torch.tensor(w, dtype=torch.float32)*torch.tensor(h, dtype=torch.float32))
            target["area"] = area

        if "keypoints" in target:
            keypoints = target["keypoints"]
            V = keypoints[:, :, 2]
            V[V == 2] = 1
            Z=keypoints[:, :, :2]
            Z = Z.contiguous().view(-1, 2 * 17)
            Z = Z / torch.tensor([w, h] * 17, dtype=torch.float32)
            all_keypoints = torch.cat([Z, V], dim=1)
            target["keypoints"] = all_keypoints

        if 'pt_coord' in target:
            pt_coord = target["pt_coord"]
            pt_coord = pt_coord.reshape(pt_coord.shape[0], -1, 2)
            pt_coord[:, :, 0] = torch.clip(pt_coord[:, :, 0], 0, w)
            pt_coord[:, :, 1] = torch.clip(pt_coord[:, :, 1], 0, h)
            pt_coord = pt_coord / torch.tensor([w, h], dtype=torch.float32)
            target["pt_coord"] = pt_coord.reshape(pt_coord.shape[0], -1)
        return image, target

class Normalize_stru3d(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target=None):
        # image = F.normalize(image, mean=self.mean, std=self.std)
        image = image / 255.0
        # # 如果是单通道图像，只除以 255
        # if image.shape[0] == 1:
        #     image = image / 255.0
        # else:
        #     # 否则进行标准化
        #     image = F.normalize(image, mean=self.mean, std=self.std)

        if target is None:
            return image, None
        target = target.copy()
        h, w = image.shape[-2:]
        if "boxes" in target:
            boxes = target["boxes"]
            assert (boxes[:, 2:] >= boxes[:, :2]).all()
            boxes = box_xyxy_to_cxcywh(boxes)
            boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32)
            target["boxes"] = boxes

        if "area" in target:
            area = target["area"]
            area = area / (torch.tensor(w, dtype=torch.float32)*torch.tensor(h, dtype=torch.float32))
            target["area"] = area

        if "keypoints" in target:
            keypoints = target["keypoints"]
            V = keypoints[:, :, 2]
            V[V == 2] = 1
            Z=keypoints[:, :, :2]
            Z = Z.contiguous().view(-1, 2 * 17)
            Z = Z / torch.tensor([w, h] * 17, dtype=torch.float32)
            all_keypoints = torch.cat([Z, V], dim=1)
            target["keypoints"] = all_keypoints

        if 'pt_coord' in target:
            pt_coord = target["pt_coord"]
            pt_coord = pt_coord.reshape(pt_coord.shape[0], -1, 2)
            pt_coord[:, :, 0] = torch.clip(pt_coord[:, :, 0], 0, w)
            pt_coord[:, :, 1] = torch.clip(pt_coord[:, :, 1], 0, h)
            pt_coord = pt_coord / torch.tensor([w, h], dtype=torch.float32)
            target["pt_coord"] = pt_coord.reshape(pt_coord.shape[0], -1)
        return image, target

class Normalize_new(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, image, target=None):
        # image = F.normalize(image, mean=self.mean, std=self.std)

        # 如果是单通道图像，只除以 255
        if image.shape[0] == 1:
            image = image / 255.0
        else:
            # 否则进行标准化
            image = F.normalize(image, mean=self.mean, std=self.std)

        if target is None:
            return image, None
        target = target.copy()
        h, w = image.shape[-2:]
        if "boxes" in target:
            boxes = target["boxes"]
            assert (boxes[:, 2:] >= boxes[:, :2]).all()
            boxes = box_xyxy_to_cxcywh(boxes)
            boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32)
            target["boxes"] = boxes

        if "area" in target:
            area = target["area"]
            area = area / (torch.tensor(w, dtype=torch.float32)*torch.tensor(h, dtype=torch.float32))
            target["area"] = area

        if "keypoints" in target:
            keypoints = target["keypoints"]
            V = keypoints[:, :, 2]
            V[V == 2] = 1
            Z=keypoints[:, :, :2]
            Z = Z.contiguous().view(-1, 2 * 17)
            Z = Z / torch.tensor([w, h] * 17, dtype=torch.float32)
            all_keypoints = torch.cat([Z, V], dim=1)
            target["keypoints"] = all_keypoints

        if 'pt_coord' in target:
            pt_coord = target["pt_coord"]
            pt_coord = pt_coord.reshape(pt_coord.shape[0], -1, 2)
            pt_coord[:, :, 0] = torch.clip(pt_coord[:, :, 0], 0, w)
            pt_coord[:, :, 1] = torch.clip(pt_coord[:, :, 1], 0, h)
            pt_coord = pt_coord / torch.tensor([w, h], dtype=torch.float32)
            target["pt_coord"] = pt_coord.reshape(pt_coord.shape[0], -1)
        return image, target

class Normalize_stru3d(object):
    def __init__(self):
        self.mean = 0
        self.std = 0

    def __call__(self, image, target=None):
        # image = F.normalize(image, mean=self.mean, std=self.std)

        # 如果是单通道图像，只除以 255
        image = image / 255

        if target is None:
            return image, None
        target = target.copy()
        h, w = image.shape[-2:]
        if "boxes" in target:
            boxes = target["boxes"]
            boxes = box_xyxy_to_cxcywh(boxes)
            boxes = boxes / torch.tensor([w, h, w, h], dtype=torch.float32)
            target["boxes"] = boxes

        if "area" in target:
            area = target["area"]
            area = area / (torch.tensor(w, dtype=torch.float32)*torch.tensor(h, dtype=torch.float32))
            target["area"] = area

        if "keypoints" in target:
            keypoints = target["keypoints"]
            V = keypoints[:, :, 2]
            V[V == 2] = 1
            Z=keypoints[:, :, :2]
            Z = Z.contiguous().view(-1, 2 * 17)
            Z = Z / torch.tensor([w, h] * 17, dtype=torch.float32)
            all_keypoints = torch.cat([Z, V], dim=1)
            target["keypoints"] = all_keypoints

        if 'pt_coord' in target:
            pt_coord = target["pt_coord"]
            pt_coord = pt_coord.reshape(pt_coord.shape[0], -1, 2)
            pt_coord[:, :, 0] = torch.clip(pt_coord[:, :, 0], 0, w)
            pt_coord[:, :, 1] = torch.clip(pt_coord[:, :, 1], 0, h)
            pt_coord = pt_coord / torch.tensor([w, h], dtype=torch.float32)
            target["pt_coord"] = pt_coord.reshape(pt_coord.shape[0], -1)
        return image, target


class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, image, target):
        for t in self.transforms:
            image, target = t(image, target)
        return image, target

    def __repr__(self):
        format_string = self.__class__.__name__ + "("
        for t in self.transforms:
            format_string += "\n"
            format_string += "    {0}".format(t)
        format_string += "\n)"
        return format_string

