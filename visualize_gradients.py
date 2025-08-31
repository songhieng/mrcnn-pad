import argparse
import torch
from torch.utils.data import DataLoader
from mrcnnpad.data import BinaryFolderDataset
from mrcnnpad.models.mrcnn import MRCNN
from mrcnnpad.models.cnn_baseline import GlobalCNN
import numpy as np
import matplotlib.pyplot as plt

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--split", type=str, default="test")
    ap.add_argument("--samples", type=int, default=128)
    return ap.parse_args()

def main():
    args = parse()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = BinaryFolderDataset(args.data_root, args.split, augment=False)
    ld = DataLoader(ds, batch_size=1, shuffle=True)
    ckpt = torch.load(args.ckpt, map_location="cpu")
    if ckpt["model"]=="mrcnn":
        net = MRCNN().to(dev)
        infer = lambda x: MRCNN.spatial_sum_logits(net(x))
    else:
        net = GlobalCNN(in_size=ckpt.get("size",128)).to(dev)
        infer = lambda x: net(x)
    net.load_state_dict(ckpt["state_dict"])
    net.eval()

    smap = None; count=0
    for x,y in ld:
        x = x.to(dev).requires_grad_(True)
        logits = infer(x)               # Bx2
        # take gradient of the true class logit wrt input
        logit = logits[0,y.item()]
        net.zero_grad()
        if x.grad is not None: x.grad.zero_()
        logit.backward()
        g = x.grad.detach().abs().cpu().squeeze().mean(0)  # HxW magnitude
        g = (g - g.min())/(g.max()-g.min() + 1e-8)
        smap = g if smap is None else smap + g
        count += 1
        if count>=args.samples: break
    smap = smap / count
    
    # Save the heatmap
    plt.imshow(smap.numpy(), cmap="viridis")
    plt.axis("off")
    plt.title("Average input-gradient magnitude")
    plt.savefig("avg_grad_map.png", bbox_inches="tight")
    print("saved avg_grad_map.png")
    
    # Compute 4x4 block analysis as per Table 4
    import numpy as np
    
    def blockify(arr, blocks=4):
        H, W = arr.shape
        h, w = H//blocks, W//blocks
        return [[arr[i*h:(i+1)*h, j*w:(j+1)*w] for j in range(blocks)] for i in range(blocks)]
    
    avg_map = smap.numpy()
    
    # 4x4 block averages:
    blocks = blockify(avg_map, 4)
    block_avgs = np.array([[b.mean() for b in row] for row in blocks])
    
    # top-25% distribution:
    thr = np.quantile(avg_map, 0.75)
    topmask = (avg_map >= thr).astype(np.float32)
    blocks_top = blockify(topmask, 4)
    block_top_pct = np.array([[b.mean()*100.0 for b in row] for row in blocks_top])
    
    np.set_printoptions(precision=1, suppress=True)
    print("Block averages (4x4):")
    print(block_avgs)
    print("Top-25% distribution % (4x4):")
    print(block_top_pct)

if __name__=="__main__":
    main()
