import torch
import torch.nn as nn
import torch.nn.functional as F
__all__ = ['CrossEntropySoftDiceLoss']

class CrossEntropySoftDiceLoss(nn.Module):
    """
    CrossEntropy + SoftDice，支持类别权重。
    - input: [N, C, H, W]
    - target: one-hot [N, C, H, W]
    """
    def __init__(self, ce_weight=1.0, dice_weight=1.0, weight=None, smooth=1e-5):
        """
        Args:
            ce_weight: CrossEntropy 部分的权重系数
            dice_weight: Dice 部分的权重系数
            weight: 用于 CrossEntropy 的类别权重（Tensor or None）
            smooth: Dice 平滑项
        """
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss(weight=weight)

    def forward(self, input, target):
        # input: [N, C, H, W], raw logits
        # target: one-hot [N, C, H, W]
        target_idx = target.argmax(dim=1)  # [N, H, W]
        ce = self.ce_loss(input, target_idx)

        prob = F.softmax(input, dim=1)
        N, C, H, W = prob.shape
        prob_flat = prob.view(N, C, -1)
        target_flat = target.view(N, C, -1)
        intersection = (prob_flat * target_flat).sum(-1)
        cardinality = prob_flat.sum(-1) + target_flat.sum(-1)
        dice_score = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1 - dice_score.mean()

        return self.ce_weight * ce + self.dice_weight * dice_loss


