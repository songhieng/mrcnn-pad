import torch
import torch.nn as nn
import torch.nn.functional as F

class LocalClassificationLoss(nn.Module):
    """
    Sum of per-cell cross-entropy over the 2×n×n map (Eq. (4)).
    Targets are scalar {0,1} per image, expanded to H×W.
    """
    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, local_logits, targets):
        """
        local_logits: Bx2xHxW
        targets: B (0 for bona-fide, 1 for spoof)
        """
        B, C, H, W = local_logits.shape
        t = targets.view(B, 1, 1).expand(B, H, W)  # BxHxW
        loss_map = self.ce(local_logits, t)        # BxHxW
        return loss_map.mean(dim=(1,2)).sum() / B  # average per-image, then batch mean
