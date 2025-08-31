from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random

class EnhancedBinaryFolderDataset(Dataset):
    """
    Enhanced dataset with better augmentation strategies
    """
    def __init__(self, root, split="train", size=128, augment=False):
        root = Path(root)/split
        self.items = []
        for cls, y in [("real",0),("spoof",1)]:
            for p in (root/cls).glob("**/*"):
                if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}:
                    self.items.append((p, y))
        self.items.sort()
        
        # Enhanced augmentation for training
        if split=="train" and augment:
            self.tf = transforms.Compose([
                transforms.Resize((size+16, size+16)),  # Slightly larger for random crop
                transforms.RandomCrop(size),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),  # More aggressive color jitter
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
                transforms.RandomApply([transforms.RandomRotation(10)], p=0.1),
                transforms.RandomApply([transforms.RandomAffine(degrees=0, translate=(0.1, 0.1))], p=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # ImageNet normalization
            ])
        else:
            self.tf = transforms.Compose([
                transforms.Resize((size,size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def __len__(self): 
        return len(self.items)

    def __getitem__(self, idx):
        p, y = self.items[idx]
        img = Image.open(p).convert("RGB")
        return self.tf(img), torch.tensor(y, dtype=torch.long)
