import argparse
import torch
from torch.utils.data import DataLoader
from mrcnnpad.data import BinaryFolderDataset
from mrcnnpad.models.mrcnn import MRCNN
from mrcnnpad.models.cnn_baseline import GlobalCNN
from mrcnnpad.attacks import make_attacker, logits_fn

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--attack", type=str, default="deepfool", choices=["fgsm","deepfool"])
    ap.add_argument("--eps", type=float, default=8/255)
    ap.add_argument("--split", type=str, default="test")
    return ap.parse_args()

def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = BinaryFolderDataset(args.data_root, args.split, augment=False)
    ld = DataLoader(ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    model_name = ckpt["model"]
    if model_name=="mrcnn":
        net = MRCNN().to(dev)
    else:
        net = GlobalCNN(in_size=ckpt.get("size",128)).to(dev)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    attacker = make_attacker(args.attack, net, eps=args.eps)

    total=0; clean_ok=0; adv_ok=0
    with torch.no_grad():
        for x,y in ld:
            x,y = x.to(dev), y.to(dev)
            clean_pred = logits_fn(model_name, net, x).argmax(1)
            adv = attacker(x, y)
            adv_pred = logits_fn(model_name, net, adv).argmax(1)
            total += y.numel()
            clean_ok += (clean_pred==y).sum().item()
            adv_ok += (adv_pred==y).sum().item()
    print({"clean_acc": clean_ok/total, "adv_acc": adv_ok/total, "attack": args.attack, "eps": args.eps})

if __name__=="__main__":
    main()
