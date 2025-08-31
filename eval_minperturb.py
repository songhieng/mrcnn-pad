import argparse
import torch
from torch.utils.data import DataLoader
from mrcnnpad.data import BinaryFolderDataset
from mrcnnpad.models.mrcnn import MRCNN
from mrcnnpad.models.cnn_baseline import GlobalCNN
from torchattacks import DeepFool
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = BinaryFolderDataset(args.data_root, args.split, augment=False)
    ld = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["model"]=="mrcnn":
        net = MRCNN().to(dev)
        infer = lambda x: MRCNN.spatial_sum_logits(net(x))
    else:
        net = GlobalCNN(in_size=ckpt.get("size",128)).to(dev)
        infer = lambda x: net(x)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    atk = DeepFool(net, steps=50)
    ratios = []
    for x,y in ld:
        x,y = x.to(dev), y.to(dev)
        with torch.no_grad():
            if infer(x).argmax(1).item() != y.item():
                continue  # already misclassified; skip
        adv = atk(x, y)  # minimal-perturbation style via DeepFool
        with torch.no_grad():
            if infer(adv).argmax(1).item() == y.item():
                continue  # attack failed; skip
        r = (adv - x).view(1, -1)
        num = torch.norm(r, p=2, dim=1)
        den = torch.norm(x.view(1, -1), p=2, dim=1)
        ratios.append((num/den).item())
    print({"rho_adv_mean": float(np.mean(ratios)), "count": len(ratios)})

if __name__ == "__main__":
    main()
