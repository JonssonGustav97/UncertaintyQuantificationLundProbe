import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# Trainable weights for loss terms
# ======================================================================================
class SumLoss(nn.Module):
    """
    Sums all loss components in a list or tensor.
    """

    def __init__(self):
        super().__init__()

    def forward(self, losses):
        """
        Args:
            losses: A list or tensor of loss terms [L1, L2, ..., Ln].
        Returns:
            A scalar tensor representing the sum of losses.
        """
        losses = torch.stack(losses)
        return losses.sum()


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, class_weights=None):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        # class_weights: 1-D tensor of length C, or None for uniform weighting
        if class_weights is not None:
            self.register_buffer(
                "class_weights", torch.as_tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def forward(self, pred, target):
        """
        pred: logits, shape [B, C, D, H, W]
        target: one-hot encoded mask, same shape [B, C, D, H, W]
        """
        pred = torch.softmax(pred, dim=1)
        pred = pred.reshape(pred.size(0), pred.size(1), -1)  # [B, C, N]
        target = target.reshape(target.size(0), target.size(1), -1).float()  # [B, C, N]

        intersection = (pred * target).sum(dim=2)  # [B, C]
        union = pred.sum(dim=2) + target.sum(dim=2)  # [B, C]

        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)  # [B, C]
        dice_per_class = dice.mean(dim=0)  # [C]

        if self.class_weights is not None:
            weights = self.class_weights.to(dice_per_class.device)
            return 1 - (weights * dice_per_class).sum() / weights.sum()
        return 1 - dice_per_class.mean()


class BCELossMultiClass(nn.Module):
    def __init__(self):
        super(BCELossMultiClass, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        # pred, target: [B, C, D, H, W]
        return self.bce(pred, target.float())


class DiceCELoss(nn.Module):
    def __init__(
        self,
        dice_weight=1.0,
        bce_weight=1.0,
        smooth=1e-5,
        class_weights=[9.492778190178797e-05, 0.1063026711344719, 3.8273065090179443, 0.06629583984613419],
    ):
        super(DiceCELoss, self).__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.smooth = smooth

        # FIX: register class_weights as a buffer so they move with .to(device).
        # Previously only DiceLoss received the weights; CrossEntropyLoss was
        # unweighted, so the tiny urethra class contributed almost zero CE gradient
        # despite having the largest weight (3.83). Half the total loss ignored urethra.
        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                torch.as_tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

        self.dice = DiceLoss(smooth=smooth, class_weights=class_weights)

    def forward(self, pred, target):
        """
        pred: logits, shape [B, C, D, H, W]
        target: class indices, shape [B, 1, D, H, W] or [B, D, H, W]
        """
        if target.ndim == 5:
            target = target.squeeze(1)
        target = target.long()

        # FIX: pass class_weights to CE so urethra gets its full gradient weight.
        # CE needs integer target; one-hot conversion for Dice comes after.
        weight = self.class_weights.to(pred.device) if self.class_weights is not None else None
        ce_loss = F.cross_entropy(pred, target, weight=weight)

        target = F.one_hot(target, num_classes=pred.size(1))
        target = target.permute(0, 4, 1, 2, 3).contiguous()
        dice_loss = self.dice(pred, target)

        total_loss = self.bce_weight * ce_loss + self.dice_weight * dice_loss
        return ce_loss, dice_loss, total_loss
