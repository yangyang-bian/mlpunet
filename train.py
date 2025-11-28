import argparse
import os
from collections import OrderedDict
import random
from albumentations import (
    Compose,
    Resize,
    Normalize,
)
from metrics import per_class_dice_score
from albumentations import Compose,  Resize, Normalize
import numpy as np
import pandas as pd
import torch
import losses
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.optim as optim
import yaml
from albumentations.core.composition import Compose
from sklearn.model_selection import train_test_split
from torch.optim import lr_scheduler
from tqdm import tqdm
import archs
from losses import CrossEntropySoftDiceLoss
from dataset import Dataset
from utils import AverageMeter, str2bool
import time
from tensorboardX import SummaryWriter
from metrics import multiclass_iou_score, multiclass_dice_score
from pathlib import Path

LOSS_NAMES = losses.__all__
LOSS_NAMES.append('BCEWithLogitsLoss')

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--name', default=None, help='model name: (default: arch+timestamp)')
    parser.add_argument('--epochs', default=100 , type=int, metavar='N', help='number of total epochs to run')
    parser.add_argument('-b', '--batch_size', default=4, type=int, metavar='N', help='mini-batch size(default: 8)')
    parser.add_argument('--num_workers', default=4, type=int)

    # model
    parser.add_argument('--arch', '-a', metavar='ARCH',
                        default='MLPUNet')  
    parser.add_argument('--deep_supervision', default=False, type=str2bool)
    parser.add_argument('--input_channels', default=1, type=int, help='input channels')
    parser.add_argument('--num_classes', default=3, type=int, help='number of classes')
    parser.add_argument('--input_w', default=96, type=int, help='image width(default: 256)')
    parser.add_argument('--input_h', default=96, type=int, help='image height(default: 256)')

    # loss
    parser.add_argument('--class_weight', default='1.0,3.0,3.0', type=str,
                    help='Comma-separated class weights, e.g. "1,1,3,5,5" for 5-class')
    parser.add_argument('--loss', default='CrossEntropySoftDiceLoss', choices=LOSS_NAMES,
                        help='loss: ' + ' | '.join(LOSS_NAMES) + ' (default: CrossEntropySoftDiceLoss)')
    # data
    parser.add_argument('--dataset', default='012A', help='dataset name') 
    parser.add_argument('--img_ext', default='.png', help='image file extension')
    parser.add_argument('--mask_ext', default='.png', help='masks file extension')

    # optimizer
    parser.add_argument('--optimizer', default='Adam', choices=['Adam', 'SGD'],
                        help='loss: ' + ' | '.join(['Adam', 'SGD']) + ' (default: Adam)')
    parser.add_argument('--lr', '--learning_rate', default=1e-4, type=float, metavar='LR',
                        help='initial learning rate(default: 1e-4)')
    parser.add_argument('--momentum', default=0.9, type=float, help='momentum')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='weight decay(default: 1e-4)')
    parser.add_argument('--nesterov', default=False, type=str2bool, help='nesterov')

    # scheduler
    parser.add_argument('--scheduler', default='CosineAnnealingLR',
                        choices=['CosineAnnealingLR', 'ReduceLROnPlateau', 'MultiStepLR', 'ConstantLR'])
    parser.add_argument('--min_lr', default=1e-3, type=float, help='minimum learning rate')
    parser.add_argument('--factor', default=0.1, type=float)
    parser.add_argument('--patience', default=2, type=int)
    parser.add_argument('--milestones', default='1,2', type=str)
    parser.add_argument('--gamma', default=2 / 3, type=float)
    parser.add_argument('--early_stopping', default=-1, type=int, metavar='N', help='early stopping (default: -1)')
    
    config = parser.parse_args()

    return config
target_epochs_num = {100}

def train(config, train_loader, model, criterion, optimizer):
    avg_meters = {'loss': AverageMeter(),
                  'iou': AverageMeter()}

    model.train()

    pbar = tqdm(total=len(train_loader))
    for input, target, _ in train_loader:
        input = input.cuda()
        target = target.cuda()

        # compute output
        if config['deep_supervision']:
            outputs = model(input)
            loss = 0
            for output in outputs:
                loss += criterion(output, target)
            loss /= len(outputs)
            target_ = target.argmax(dim=1)  # 转成 label index
            iou = multiclass_iou_score(outputs[-1], target_, num_classes=config['num_classes'],skip_background=True)
            dice = multiclass_dice_score(outputs[-1], target_, num_classes=config['num_classes'],skip_background=True)
        else:
            output = model(input)
            loss = criterion(output, target)
            target_ = target.argmax(dim=1)  # 转成 label index
            iou = multiclass_iou_score(output, target_, num_classes=config['num_classes'],skip_background=True)
            dice = multiclass_dice_score(output, target_, num_classes=config['num_classes'],skip_background=True)
        # compute gradient and do optimizing step
        optimizer.zero_grad()
        loss.backward() 
        optimizer.step()

        avg_meters['loss'].update(loss.item(), input.size(0))
        avg_meters['iou'].update(iou, input.size(0))

        postfix = OrderedDict([
            ('loss', avg_meters['loss'].avg),
            ('iou', avg_meters['iou'].avg),
        ])
        pbar.set_postfix(postfix)
        pbar.update(1)
    pbar.close()

    return OrderedDict([('loss', avg_meters['loss'].avg),
                        ('iou', avg_meters['iou'].avg)])

def validate(config, val_loader, model, criterion):
    avg_meters = {'loss': AverageMeter(), 'iou': AverageMeter(), 'dice': AverageMeter()}

    model.eval()
    class_dice_accumulator = None
    class_counts = None

    with torch.no_grad():
        pbar = tqdm(total=len(val_loader))
        for input, target, _ in val_loader:
            input = input.cuda()
            target = target.cuda()

            if config['deep_supervision']:
                outputs = model(input)
                loss = sum([criterion(o, target) for o in outputs]) / len(outputs)
                pred = outputs[-1]
            else:
                pred = model(input)
                loss = criterion(pred, target)

            target_ = target.argmax(dim=1)

            iou = multiclass_iou_score(pred, target_, num_classes=config['num_classes'], skip_background=True)
            dice = multiclass_dice_score(pred, target_, num_classes=config['num_classes'], skip_background=True)
            per_class_dice = per_class_dice_score(pred, target_, num_classes=config['num_classes'], skip_background=True)

            # ✅ 打印当前 batch 每类 Dice（如果该类出现）
            print("\n🎯 Batch Dice (only if class appears):")
            for i, d in enumerate(per_class_dice, 1):
                print(f"  Class {i}: {d:.4f}" if not np.isnan(d) else f"  Class {i}: N/A")

            # ✅ 初始化累计器
            if class_dice_accumulator is None:
                class_dice_accumulator = np.zeros(len(per_class_dice))
                class_counts = np.zeros(len(per_class_dice))

            # ✅ 避免 nan 传播
            for i, d in enumerate(per_class_dice):
                if not np.isnan(d):
                    class_dice_accumulator[i] += d * input.size(0)
                    class_counts[i] += input.size(0)

            avg_meters['loss'].update(loss.item(), input.size(0))
            avg_meters['iou'].update(iou, input.size(0))
            avg_meters['dice'].update(dice, input.size(0))

            pbar.set_postfix(OrderedDict([
                ('loss', avg_meters['loss'].avg),
                ('iou', avg_meters['iou'].avg),
                ('dice', avg_meters['dice'].avg)
            ]))
            pbar.update(1)
        pbar.close()

    class_dice_avg = [
        acc / count if count != 0 else np.nan
        for acc, count in zip(class_dice_accumulator, class_counts)
    ]

    print("\n📊 Per-Class Dice (Epoch Average):")
    for i, d in enumerate(class_dice_avg, 1):
        print(f"  Class {i}: {d:.4f}" if not np.isnan(d) else f"  Class {i}: N/A")

    return OrderedDict([
        ('loss', avg_meters['loss'].avg),
        ('iou', avg_meters['iou'].avg),
        ('dice', avg_meters['dice'].avg),
        ('class_dice', class_dice_avg)
    ])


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
    config = vars(parse_args())
    
    current_time = time.strftime("%Y-%m-%dT%H:%M", time.localtime())
    my_writer = SummaryWriter()

    if config['name'] is None:
        if config['deep_supervision']:
            config['name'] = '%s_%s_wDS' % (config['dataset'], config['arch'])
        else:
            config['name'] = '%s_%s_woDS' % (config['dataset'], config['arch'])

    os.makedirs('F:/models/%s' % config['name'], exist_ok=True)

    print('-' * 20)
    for key in config:
        print('%s: %s' % (key, config[key]))
    print('-' * 20)

    with open('F:/models/%s/config.yml' % config['name'], 'w') as f:
        yaml.dump(config, f)

    # define loss function (criterion)
    if config['loss'] == 'BCEWithLogitsLoss':
       criterion = nn.BCEWithLogitsLoss().cuda()
    elif config['loss'] == 'CrossEntropySoftDiceLoss':
       # 如果 class_weight 被传入字符串，解析为 tensor
       if isinstance(config['class_weight'], str):
         class_weights = torch.tensor([float(w) for w in config['class_weight'].split(',')]).float().cuda()
       else:
         class_weights = None
       criterion = CrossEntropySoftDiceLoss(weight=class_weights).cuda()
    else:
       criterion = losses.__dict__[config['loss']]().cuda()

    cudnn.benchmark = True

    # create model
    model = archs.__dict__[config['arch']](num_classes=config['num_classes'],
                                           input_channels=config['input_channels'],
                                           deep_supervision=config['deep_supervision'],
                                           img_size=config['input_h'])

    model = model.cuda()

    params = filter(lambda p: p.requires_grad, model.parameters())
    if config['optimizer'] == 'Adam':
        optimizer = optim.Adam(
            params, lr=config['lr'], weight_decay=config['weight_decay'])
    elif config['optimizer'] == 'SGD':
        optimizer = optim.SGD(params, lr=config['lr'], momentum=config['momentum'],
                              nesterov=config['nesterov'], weight_decay=config['weight_decay'])
    else:
        raise NotImplementedError

    if config['scheduler'] == 'CosineAnnealingLR':
        scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config['min_lr'])
    elif config['scheduler'] == 'ReduceLROnPlateau':
        scheduler = lr_scheduler.ReduceLROnPlateau(optimizer, factor=config['factor'], patience=config['patience'],
                                                   verbose=1, min_lr=config['min_lr'])
    elif config['scheduler'] == 'MultiStepLR':
        scheduler = lr_scheduler.MultiStepLR(optimizer, milestones=[int(e) for e in config['milestones'].split(',')],
                                             gamma=config['gamma'])
    elif config['scheduler'] == 'ConstantLR':
        scheduler = None
    else:
        raise NotImplementedError

   
    
    # 构造图像目录路径
    image_dir = Path("E:/MLPUnet/inputs") / config['dataset'] / "images"
    mask_dir = Path("E:/MLPUNet/inputs") / config['dataset'] / "masks"
    img_paths = list(image_dir.glob(f"*{config['img_ext'].lower()}"))

    img_ids = [p.stem for p in img_paths]


    train_img_ids, val_img_ids = train_test_split(img_ids, test_size=0.2, random_state=41)

    import albumentations as A

    train_transform = A.Compose([
       A.RandomRotate90(),
       A.HorizontalFlip(p=0.5),
       A.VerticalFlip(p=0.5),
       A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.7),
       A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
       A.Resize(config['input_h'], config['input_w']),
       A.Normalize(),
    ])

    val_transform = Compose([
       Resize(config['input_h'], config['input_w']),
       Normalize(),
    ])

    train_dataset = Dataset(
        img_ids=train_img_ids,
        img_dir=str(image_dir), 
        mask_dir=str(mask_dir),
        img_ext=config['img_ext'],
        mask_ext=config['mask_ext'],
        num_classes=config['num_classes'],
        transform=train_transform)
    val_dataset = Dataset(
        img_ids=val_img_ids,
        img_dir=str(image_dir), 
        mask_dir=str(mask_dir),
        img_ext=config['img_ext'],
        mask_ext=config['mask_ext'],
        num_classes=config['num_classes'],
        transform=val_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        drop_last=True,
        pin_memory=False)
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        drop_last=False,
        pin_memory=False)

    log = OrderedDict([
        ('epoch', []),
        ('lr', []),
        ('loss', []),
        ('iou', []),
        ('val_loss', []),
        ('val_iou', []),
        ('val_dice', []),
    ])

    best_iou = 0

    for epoch in range(config['epochs']):
        print('Epoch [%d/%d]' % (epoch, config['epochs']))
    
        # train for one epoch
        train_log = train(config, train_loader, model, criterion, optimizer)
        # evaluate on validation set
        val_log = validate(config, val_loader, model, criterion)

        if config['scheduler'] == 'CosineAnnealingLR':
            scheduler.step()
        elif config['scheduler'] == 'ReduceLROnPlateau':
            scheduler.step(val_log['loss'])

        print('loss %.4f - iou %.4f - val_loss %.4f - val_iou %.4f'
              % (train_log['loss'], train_log['iou'], val_log['loss'], val_log['iou']))

        log['epoch'].append(epoch)
        log['lr'].append(config['lr'])
        log['loss'].append(train_log['loss'])
        log['iou'].append(train_log['iou'])
        log['val_loss'].append(val_log['loss'])
        log['val_iou'].append(val_log['iou'])
        log['val_dice'].append(val_log['dice'])

        pd.DataFrame(log).to_csv('F:/models/%s/log.csv' % config['name'], index=False)

        my_writer.add_scalar('loss', train_log['loss'], global_step=epoch)
        my_writer.add_scalar('iou', train_log['iou'], global_step=epoch)
        my_writer.add_scalar('val_loss', val_log['loss'], global_step=epoch)
        my_writer.add_scalar('val_iou', val_log['iou'], global_step=epoch)
        my_writer.add_scalar('val_dice', val_log['dice'], global_step=epoch)

        if val_log['iou'] > best_iou:
            torch.save(model.state_dict(), 'F:/models/%s/model.pth' % config['name'])
            best_iou = val_log['iou']
            print("=> saved best model")

        # Checkpoint saving after each epoch
        ckpt_path = f"F:/models/{config['name']}/model_epoch{epoch+1:03d}.pth"
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_log['iou'],
            'val_dice': val_log['dice']
        }, ckpt_path)
        print(f"=> checkpoint saved to {ckpt_path}")

        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
