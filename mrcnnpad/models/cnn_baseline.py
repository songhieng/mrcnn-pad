import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalCNN(nn.Module):
    """
    Global CNN with FC head similar to Table 1 (but for larger inputs).
    Uses valid convs + 2x pool layers, then a linear head -> 2 classes.
    """
    def __init__(self, in_size=128):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 20, kernel_size=3, stride=1, padding=0)
        self.pool1 = nn.MaxPool2d(2,2)
        self.conv2 = nn.Conv2d(20, 30, kernel_size=4, stride=1, padding=0)
        self.conv3 = nn.Conv2d(30, 40, kernel_size=4, stride=1, padding=0)
        self.conv4 = nn.Conv2d(40, 55, kernel_size=3, stride=1, padding=0)
        self.pool2 = nn.MaxPool2d(2,2)

        # compute flattened dim dynamically
        with torch.no_grad():
            dummy = torch.zeros(1,3,in_size,in_size)
            h = self.pool2(F.relu(self.conv4(F.relu(self.conv3(F.relu(self.conv2(self.pool1(F.relu(self.conv1(dummy))))))))))
            flat = h.view(1,-1).shape[1]

        self.fc = nn.Linear(flat, 2)
        nn.init.kaiming_normal_(self.fc.weight, nonlinearity="linear")
        nn.init.zeros_(self.fc.bias)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.pool1(F.relu(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pool2(x)
        x = x.flatten(1)
        return self.fc(x)  # logits Bx2
