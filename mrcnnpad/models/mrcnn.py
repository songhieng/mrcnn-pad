import torch
import torch.nn as nn
import torch.nn.functional as F

class MRCNN(nn.Module):
    """
    MRCNN (fully-convolutional head) closely following Table 2:
    Conv1: 3x3(3->20), Conv2:4x4(20->30), Conv3:4x4(30->40),
    Conv4:3x3(40->50), Pool(2x2), Conv5:3x3(50->2), Pool(2x2)
    No padding (valid convs) to encourage smaller receptive fields.
    Input: Bx3xH xW (>= ~64). Output: Bx2xH' xW' (H',W' depend on H,W).
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv2d(20, 30, kernel_size=4, stride=1, padding=0)
        self.conv3 = nn.Conv2d(30, 40, kernel_size=4, stride=1, padding=0)
        self.conv4 = nn.Conv2d(40, 50, kernel_size=3, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv5 = nn.Conv2d(50, 2, kernel_size=3, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Kaiming init for convs
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = F.relu(self.conv1(x))   # -> Bx20xh1xw1
        x = F.relu(self.conv2(x))   # -> Bx30xh2xw2
        x = F.relu(self.conv3(x))   # -> Bx30xh3xw3
        x = F.relu(self.conv4(x))   # -> Bx50xh4xw4
        x = self.pool1(x)           # -> Bx50xh5xw5
        x = self.conv5(x)           # -> Bx2xh6xw6 (logits per local patch)
        x = self.pool2(x)           # -> Bx2x n x n   (probability map grid)
        return x  # local logits (not softmaxed)

    @staticmethod
    def spatial_sum_logits(local_logits):
        """
        Sum over spatial grid to produce global 2-logit vector.
        local_logits: Bx2xHxW
        returns: Bx2
        """
        return local_logits.flatten(2).sum(dim=2)
