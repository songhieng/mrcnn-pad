import argparse
import yaml
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
from mrcnnpad.data import BinaryFolderDataset
from mrcnnpad.models.mrcnn import MRCNN
from mrcnnpad.models.cnn_baseline import GlobalCNN
from mrcnnpad.losses import LocalClassificationLoss
from mrcnnpad.utils import set_seed

def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--model", type=str, default="mrcnn", choices=["mrcnn","cnn","cnn_occ"])
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)  # More epochs
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", type=str, default="ckpt_enhanced.pt")
    ap.add_argument("--scheduler", action="store_true", help="Use cosine annealing scheduler")
    return ap.parse_args()

def black_occ(x, max_size=10):
    # random 1 black square per image with side in [6, max_size]
    B,C,H,W = x.shape
    side = torch.randint(6, max_size+1, (B,))
    for i in range(B):
        s = int(side[i])
        r = torch.randint(0, max(1,H-s), (1,)).item()
        c = torch.randint(0, max(1,W-s), (1,)).item()
        x[i,:,r:r+s,c:c+s] = 0.0
    return x

def main():
    args = parse()
    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # datasets
    train_ds = BinaryFolderDataset(args.data_root, "train", size=args.size, augment=True)
    dev_ds   = BinaryFolderDataset(args.data_root, "dev",   size=args.size, augment=False)

    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    dev_ld   = DataLoader(dev_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Training samples: {len(train_ds)}")
    print(f"Dev samples: {len(dev_ds)}")

    # model + loss
    if args.model=="mrcnn":
        net = MRCNN().to(device)
        criterion = LocalClassificationLoss()
    elif args.model in {"cnn","cnn_occ"}:
        net = GlobalCNN(in_size=args.size).to(device)
        criterion = torch.nn.CrossEntropyLoss()
    
    opt = AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)  # Added weight decay
    
    # Learning rate scheduler
    if args.scheduler:
        scheduler = CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
        print("Using cosine annealing scheduler")
    else:
        scheduler = None

    best_dev = 0.0
    patience = 10
    patience_counter = 0
    
    for epoch in range(1, args.epochs+1):
        net.train()
        pbar = tqdm(train_ld, desc=f"epoch {epoch}")
        total = 0; correct = 0
        epoch_loss = 0.0
        
        for x,y in pbar:
            x,y = x.to(device), y.to(device)
            if args.model=="cnn_occ":
                x = black_occ(x)

            opt.zero_grad()
            if args.model=="mrcnn":
                local_logits = net(x)                   # Bx2xHxW
                loss = criterion(local_logits, y)
                logits = MRCNN.spatial_sum_logits(local_logits)  # Bx2
            else:
                logits = net(x)                        # Bx2
                loss = criterion(logits, y)

            loss.backward()
            opt.step()

            pred = logits.argmax(dim=1)
            total += y.numel()
            correct += (pred==y).sum().item()
            epoch_loss += loss.item()
            
            pbar.set_postfix(loss=float(loss), acc=correct/total, lr=opt.param_groups[0]['lr'])

        # Update learning rate
        if scheduler:
            scheduler.step()

        # simple dev accuracy
        net.eval()
        d_total=0; d_correct=0; dev_loss = 0.0
        with torch.no_grad():
            for x,y in dev_ld:
                x,y = x.to(device), y.to(device)
                if args.model=="mrcnn":
                    local_logits = net(x)
                    loss = criterion(local_logits, y)
                    logits = MRCNN.spatial_sum_logits(local_logits)
                else:
                    logits = net(x)
                    loss = criterion(logits, y)
                
                d_total += y.numel()
                d_correct += (logits.argmax(1)==y).sum().item()
                dev_loss += loss.item()
        
        dev_acc = d_correct/d_total
        avg_train_loss = epoch_loss / len(train_ld)
        avg_dev_loss = dev_loss / len(dev_ld)
        
        print(f"[epoch {epoch}] train_loss={avg_train_loss:.4f}, dev_loss={avg_dev_loss:.4f}, dev_acc={dev_acc:.4f}, lr={opt.param_groups[0]['lr']:.2e}")
        
        if dev_acc>best_dev:
            best_dev = dev_acc
            torch.save({"model":args.model, "state_dict":net.state_dict(), "size":args.size, "epoch":epoch}, args.out)
            print(f"saved {args.out} (dev_acc={best_dev:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

if __name__=="__main__":
    main()
