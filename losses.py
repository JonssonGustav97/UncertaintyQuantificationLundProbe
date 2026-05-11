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


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss for small-structure segmentation.
    Tversky generalises Dice with asymmetric FP/FN weighting (beta > alpha = recall-focused).
    The focal exponent gamma up-weights hard classes automatically — no class weights needed.
    Background (class 0) is excluded; loss is averaged over foreground classes only.

    Recommended defaults for small structures: alpha=0.3, beta=0.7, gamma=0.75
    """

    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-5):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred:   logits [B, C, D, H, W]
        target: one-hot [B, C, D, H, W]
        """
        pred = torch.softmax(pred, dim=1)
        pred = pred.reshape(pred.size(0), pred.size(1), -1)  # [B, C, N]
        target = target.reshape(target.size(0), target.size(1), -1).float()

        # exclude background (class 0)
        pred = pred[:, 1:, :]
        target = target[:, 1:, :]

        tp = (pred * target).sum(dim=2)  # [B, C-1]
        fp = (pred * (1 - target)).sum(dim=2)
        fn = ((1 - pred) * target).sum(dim=2)

        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        focal_tversky = (1 - tversky.mean(dim=0)) ** self.gamma  # [C-1]
        return focal_tversky.mean()


class FocalTverskyCELoss(nn.Module):
    """
    Focal Tversky + weighted Cross Entropy.

    Drop-in replacement for DiceCELoss with the same return signature:
        (ce_loss, focal_tversky_loss, total_loss)

    CE includes background with a low but non-zero weight to keep the model
    anchored against spurious foreground predictions.
    Default CE weights: background=0.1, others scaled from training-set frequencies.
    """

    def __init__(
        self,
        tversky_weight=1.0,
        ce_weight=1.0,
        alpha=0.3,
        beta=0.7,
        gamma=0.75,
        smooth=1e-5,
        class_weights=[
            0.1,
            0.1063026711344719,
            3.8273065090179443,
            0.06629583984613419,
        ],
    ):
        super().__init__()
        self.tversky_weight = tversky_weight
        self.ce_weight = ce_weight
        self.tversky = FocalTverskyLoss(
            alpha=alpha, beta=beta, gamma=gamma, smooth=smooth
        )

        if class_weights is not None:
            self.register_buffer(
                "class_weights", torch.as_tensor(class_weights, dtype=torch.float32)
            )
        else:
            self.class_weights = None

    def forward(self, pred, target):
        """
        pred:   logits [B, C, D, H, W]
        target: class indices [B, 1, D, H, W] or [B, D, H, W]
        """
        if target.ndim == 5:
            target = target.squeeze(1)
        target = target.long()

        weight = (
            self.class_weights.to(pred.device)
            if self.class_weights is not None
            else None
        )
        ce_loss = F.cross_entropy(pred, target, weight=weight)

        target_onehot = F.one_hot(target, num_classes=pred.size(1))
        target_onehot = target_onehot.permute(0, 4, 1, 2, 3).contiguous()
        ft_loss = self.tversky(pred, target_onehot)

        total_loss = self.ce_weight * ce_loss + self.tversky_weight * ft_loss
        return ce_loss, ft_loss, total_loss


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
        # class_weights=[9.492778190178797e-05, 0.1063026711344719, 3.8273065090179443, 0.06629583984613419],
        class_weights=None,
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
                "class_weights", torch.as_tensor(class_weights, dtype=torch.float32)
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
        weight = (
            self.class_weights.to(pred.device)
            if self.class_weights is not None
            else None
        )
        ce_loss = F.cross_entropy(pred, target, weight=weight)

        target = F.one_hot(target, num_classes=pred.size(1))
        target = target.permute(0, 4, 1, 2, 3).contiguous()
        dice_loss = self.dice(pred, target)

        total_loss = self.bce_weight * ce_loss + self.dice_weight * dice_loss
        return ce_loss, dice_loss, total_loss
