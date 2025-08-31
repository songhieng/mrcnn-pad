import argparse
import torch
from torch.utils.data import DataLoader
from mrcnnpad.data import BinaryFolderDataset
from mrcnnpad.models.mrcnn import MRCNN
from mrcnnpad.models.cnn_baseline import GlobalCNN
from mrcnnpad.metrics import compute_rates

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--split", type=str, default="test", choices=["dev","test"])
    ap.add_argument("--ckpt", type=str, required=True)
    return ap.parse_args()

def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = BinaryFolderDataset(args.data_root, args.split, augment=False)
    ld = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["model"]=="mrcnn":
        net = MRCNN().to(dev)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        infer = lambda x: MRCNN.spatial_sum_logits(net(x))
    else:
        net = GlobalCNN(in_size=ckpt.get("size",128)).to(dev)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        infer = lambda x: net(x)

    ys=[]; ps=[]
    with torch.no_grad():
        for x,y in ld:
            x = x.to(dev)
            logits = infer(x)
            pred = logits.argmax(1).cpu()
            ys.append(y); ps.append(pred)
    import torch as T
    y = T.cat(ys).numpy(); p = T.cat(ps).numpy()
    m = compute_rates(y, p)
    print(m)

if __name__=="__main__":
    main()
