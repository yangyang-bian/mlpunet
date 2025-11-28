import argparse
import os
from glob import glob
import random
import numpy as np
import cv2
import torch
import torch.backends.cudnn as cudnn
import yaml
from albumentations import Compose, Resize, Normalize
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import archs
from dataset import Dataset
from metrics import iou_score, indicators
from utils import AverageMeter


def dice_per_class(pred, target, num_classes):
    """
    返回每一类的 Dice 系数，列表形式
    """
    dice_list = []
    for cls in range(num_classes):
        pred_cls = (pred == cls).astype(np.uint8)
        target_cls = (target == cls).astype(np.uint8)
        intersection = (pred_cls * target_cls).sum()
        union = pred_cls.sum() + target_cls.sum()
        if union == 0:
            dice = np.nan  # 忽略没有该类的情况
        else:
            dice = 2 * intersection / union
        dice_list.append(dice)
    return dice_list


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', default='012A_MLPUNet_woDS', help='model name')
    args = parser.parse_args()
    return args


def seed_torch(seed=1002):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def main():
    seed_torch()
    args = parse_args()

    with open(f'F:/models/{args.name}/config.yml', 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    print('-' * 20)
    for key in config:
        print(f'{key}: {config[key]}')
    print('-' * 20)

    cudnn.benchmark = True

    print(f"=> creating model {config['arch']}")
    model = archs.__dict__[config['arch']](
        num_classes=config['num_classes'],
        input_channels=config['input_channels'],
        deep_supervision=config['deep_supervision'],
        img_size=config['input_h'])
    model = model.cuda()

    # 路径定义
    image_dir = os.path.join("E:/MLPUnt/inputs", config['dataset'], 'images')
    mask_dir = os.path.join("E:/MLPUNet/inputs", config['dataset'], 'masks')

    img_paths = sorted(glob(os.path.join(image_dir, '*' + config['img_ext'])))
    img_ids = [os.path.splitext(os.path.basename(p))[0] for p in img_paths]

    if len(img_ids) == 0:
        raise FileNotFoundError(f"[❌] 没有找到图像，请检查路径是否正确: {image_dir}")

    # ✅ 与 train.py 保持一致的验证集划分
    train_img_ids, val_img_ids = train_test_split(img_ids, test_size=0.2, random_state=41)


    checkpoint = torch.load(f'F:/models/{args.name}/model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])

    model.eval()

    val_transform = Compose([
        Resize(config['input_h'], config['input_w']),
        Normalize(mean=(0.5,), std=(0.5,)),  # 单通道灰度图
    ])

    val_dataset = Dataset(
        img_ids=val_img_ids,
        img_dir=image_dir,
        mask_dir=mask_dir,
        img_ext=config['img_ext'],
        mask_ext=config['mask_ext'],
        num_classes=config['num_classes'],
        transform=val_transform)

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False)

    output_base = os.path.join('E:/MLPUNet/outputs', args.name)
    viz_out_dir = os.path.join(output_base, "viz")
    os.makedirs(viz_out_dir, exist_ok=True)

    with torch.no_grad():
        from collections import Counter
        label_counts = Counter()
        all_dice_12 = []
        all_metrics = {
            'iou': [],
            'dice': [],
            'hd95': [],
            'recall': []
        }

        for input, target, meta in tqdm(val_loader, total=len(val_loader)):
            gt_mask = np.argmax(target[0].cpu().numpy(), axis=0).astype('uint8')
            labels_present = np.unique(gt_mask)
            label_counts.update(labels_present.tolist())
            input = input.cuda()

            output = model(input)
            output = torch.softmax(output, dim=1).cpu().numpy()
            pred_mask = np.argmax(output[0], axis=0).astype('uint8')

            dice_list = dice_per_class(pred_mask, gt_mask, num_classes=config['num_classes'])
            selected_dices = [dice_list[1], dice_list[2]]
            all_dice_12.append(selected_dices)

            # 计算其他指标
            iou_, dice_, hd95_, recall_, specificity_, precision_ = indicators(output, target)

            # 将这些指标加入汇总
            all_metrics['iou'].append(iou_)
            all_metrics['dice'].append(dice_)
            all_metrics['hd95'].append(hd95_)
            all_metrics['recall'].append(recall_)

            img_id = meta['img_id'][0]
            img_path = os.path.join(image_dir, img_id + config['img_ext'])
            orig_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

            pred_vis = cv2.applyColorMap((pred_mask * 50).astype('uint8'), cv2.COLORMAP_JET)
            gt_vis = cv2.applyColorMap((gt_mask * 50).astype('uint8'), cv2.COLORMAP_JET)
            orig_vis = cv2.cvtColor(orig_img, cv2.COLOR_GRAY2BGR)

            pred_vis = cv2.resize(pred_vis, (config['input_w'], config['input_h']))
            gt_vis = cv2.resize(gt_vis, (config['input_w'], config['input_h']))
            orig_vis = cv2.resize(orig_vis, (config['input_w'], config['input_h']))

            concat_img = cv2.hconcat([pred_vis, gt_vis, orig_vis])
            save_path = os.path.join(viz_out_dir, img_id + ".png")
            cv2.imwrite(save_path, concat_img)

    print("\n📊 每类标签在验证集中出现的次数（来自 ground truth）：")
    for cls_id in range(config['num_classes']):
        count = label_counts.get(cls_id, 0)
        print(f"  Class {cls_id}: {count} 张图像中出现")

    # ✅ Dice 输出统计
    all_dice_12 = np.array(all_dice_12)
    mean_dice = np.nanmean(all_dice_12, axis=0)
    std_dice = np.nanstd(all_dice_12, axis=0)

    names = ['zuoxinshi', 'Myocardium']
    print("📊 Dice scores for classes 1~2:")
    for i in range(len(names)):
        print(f"{names[i]}: {mean_dice[i]:.4f} ± {std_dice[i]:.4f}")

    # ✅ 其他指标输出统计
    print("\n📊 计算的其他指标（所有图像的平均值）：")
    for metric, values in all_metrics.items():
        mean_value = np.mean(values)
        print(f"{metric.capitalize()}: {mean_value:.4f}")

    print(f"✅ 已完成 {len(val_img_ids)} 张图像的预测、拼图与保存。")


if __name__ == '__main__':
    main()
