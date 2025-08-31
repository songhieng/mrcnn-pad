from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class BinaryFolderDataset(Dataset):
    """
    root/{split}/{class}/image.(jpg|png)
    class in {"real","spoof"} -> targets {0,1}
    """
    def __init__(self, root, split="train", size=128, augment=False):
        root = Path(root)/split
        self.items = []
        for cls, y in [("real",0),("spoof",1)]:
            for p in (root/cls).glob("**/*"):
                if p.suffix.lower() in {".jpg",".jpeg",".png",".bmp"}:
                    self.items.append((p, y))
        self.items.sort()
        T = []
        if split=="train" and augment:
            T += [
                transforms.ColorJitter(0.1,0.1,0.1,0.05),
                transforms.RandomHorizontalFlip(0.1),
                transforms.RandomApply([transforms.GaussianBlur(3)], p=0.1),
            ]
        T += [transforms.Resize((size,size)), transforms.ToTensor()]
        self.tf = transforms.Compose(T)

    def __len__(self): 
        return len(self.items)

    def __getitem__(self, idx):
        p, y = self.items[idx]
        img = Image.open(p).convert("RGB")
        return self.tf(img), torch.tensor(y, dtype=torch.long)
