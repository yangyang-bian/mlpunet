import torch
from medpy.metric.binary import jc, dc, hd, hd95, recall, specificity, precision


def iou_score(output, target):
    smooth = 1e-5

    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5
    intersection = (output_ & target_).sum()
    union = (output_ | target_).sum()
    iou = (intersection + smooth) / (union + smooth)
    dice = (2* iou) / (iou+1)
    return iou, dice


def dice_coef(output, target):
    smooth = 1e-5

    output = torch.sigmoid(output).view(-1).data.cpu().numpy()
    target = target.view(-1).data.cpu().numpy()
    intersection = (output * target).sum()

    return (2. * intersection + smooth) / \
        (output.sum() + target.sum() + smooth)

import torch
import torch.nn.functional as F

def per_class_dice_score(pred, target, num_classes, skip_background=False):
    smooth = 1e-5
    pred = torch.argmax(pred, dim=1)  # B, H, W
    pred = pred.view(-1)
    target = target.view(-1)

    dice_per_class = []
    class_range = range(1, num_classes) if skip_background else range(num_classes)
    for c in class_range:
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        if target_c.sum() == 0:
            dice_per_class.append(np.nan)  # 该类未出现
        else:
            intersection = (pred_c * target_c).sum()
            dice = (2. * intersection + smooth) / (pred_c.sum() + target_c.sum() + smooth)
            dice_per_class.append(dice.item())

    return dice_per_class

def indicators(output, target):
    if torch.is_tensor(output):
        output = torch.sigmoid(output).data.cpu().numpy()
    if torch.is_tensor(target):
        target = target.data.cpu().numpy()
    output_ = output > 0.5
    target_ = target > 0.5

    iou_ = jc(output_, target_)
    dice_ = dc(output_, target_)
    hd_ = hd(output_, target_)
    hd95_ = hd95(output_, target_)
    recall_ = recall(output_, target_)
    specificity_ = specificity(output_, target_)
    precision_ = precision(output_, target_)

    return iou_, dice_, hd_, hd95_, recall_, specificity_, precision_
import numpy as np
import torch
def multiclass_iou_score(output, target, num_classes, skip_background=True):  # ✅ 添加参数
    pred = torch.argmax(output, dim=1)
    iou_list = []

    class_range = range(1, num_classes) if skip_background else range(num_classes)  # ✅ 控制类别范围

    for cls in class_range:
        pred_inds = (pred == cls)
        target_inds = (target == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            iou = float('nan')
        else:
            iou = intersection / (union + 1e-6)

        iou_list.append(iou)

    valid_ious = [i for i in iou_list if not np.isnan(i)]
    return sum(valid_ious) / len(valid_ious)

def multiclass_dice_score(output, target, num_classes, skip_background=True):  # ✅ 添加参数
    pred = torch.argmax(output, dim=1)
    dice_list = []

    class_range = range(1, num_classes) if skip_background else range(num_classes)  # ✅ 控制类别范围

    for cls in class_range:
        pred_inds = (pred == cls)
        target_inds = (target == cls)

        intersection = (pred_inds & target_inds).sum().item()
        pred_sum = pred_inds.sum().item()
        target_sum = target_inds.sum().item()

        if pred_sum + target_sum == 0:
            dice = float('nan')
        else:
            dice = 2 * intersection / (pred_sum + target_sum + 1e-6)

        dice_list.append(dice)

    valid_dices = [d for d in dice_list if not np.isnan(d)]
    return sum(valid_dices) / len(valid_dices)
