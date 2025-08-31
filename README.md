# MRCNN-PAD (Reproduction)

Reproduction of **Ma et al., "A novel face presentation attack detection scheme based on multi-regional convolutional neural networks (MRCNN)"** (Pattern Recognition Letters, 2020).

This implementation provides a clean, reproducible PyTorch codebase that replicates the key contributions of the paper:

- **MRCNN Architecture**: Fully-convolutional head producing 2×n×n probability maps
- **Local Classification Loss**: Sum of per-patch cross-entropies (Eq. 4)
- **Baseline Comparisons**: Global CNN and CNN with random occlusion
- **Comprehensive Metrics**: HTER, APCER, BPCER, ACER
- **Adversarial Robustness**: FGSM + DeepFool evaluation
- **Gradient Visualization**: Average gradient distribution maps

## 🏗️ Project Structure

```
mrcnn-pad/
├─ README.md                 # This file
├─ requirements.txt          # Dependencies
├─ train.py                  # Training script
├─ eval.py                   # Evaluation script (metrics)
├─ eval_adv.py              # Adversarial robustness evaluation
├─ eval_minperturb.py        # Minimum perturbation amplitude (Eq. 3)
├─ visualize_gradients.py    # Gradient distribution visualization
├─ mrcnnpad/                # Core package
│  ├─ __init__.py
│  ├─ models/               # Model implementations
│  │  ├─ mrcnn.py          # MRCNN (fully-conv head)
│  │  └─ cnn_baseline.py   # Global CNN baseline
│  ├─ losses.py             # Local classification loss
│  ├─ data.py               # Dataset loader
│  ├─ metrics.py            # HTER/APCER/BPCER/ACER
│  ├─ attacks.py            # FGSM/DeepFool attacks
│  └─ utils.py              # Utilities (seeds, etc.)
└─ configs/                 # Configuration files
   └─ default.yaml
```

## 🚀 Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
```

### 2. Data Preparation

Organize your dataset (e.g., Replay-Attack, OULU-NPU Protocol I, SiW Protocol I) as:

```
data/<dataset_name>/
├─ train/
│  ├─ real/*.png          # Bona fide images
│  └─ spoof/*.png         # Spoof images
├─ dev/
│  ├─ real/*.png
│  └─ spoof/*.png
└─ test/
   ├─ real/*.png
   └─ spoof/*.png
```

**Note**: Face crops are recommended (e.g., with `facenet-pytorch` MTCNN) and will be resized to 128×128 by the loader.

### 3. Training

```bash
# Train MRCNN (fully-convolutional head)
python train.py --data_root data/replay_attack --model mrcnn --epochs 30 --out ckpt_mrcnn.pt

# Train Global CNN baseline
python train.py --data_root data/replay_attack --model cnn --epochs 30 --out ckpt_cnn.pt

# Train CNN with random occlusion during training
python train.py --data_root data/replay_attack --model cnn_occ --epochs 30 --out ckpt_cnn_occ.pt
```

### 4. Evaluation

```bash
# Compute HTER/APCER/BPCER/ACER metrics
python eval.py --data_root data/replay_attack --split test --ckpt ckpt_mrcnn.pt
```

### 5. Adversarial Robustness

```bash
# Test against DeepFool attack
python eval_adv.py --data_root data/replay_attack --split test --ckpt ckpt_mrcnn.pt --attack deepfool

# Test against FGSM attack
python eval_adv.py --data_root data/replay_attack --split test --ckpt ckpt_cnn.pt --attack fgsm --eps 0.031

# Compute minimum perturbation amplitude (Eq. 3 in paper)
python eval_minperturb.py --data_root data/replay_attack --split test --ckpt ckpt_mrcnn.pt
```

### 6. Gradient Visualization

```bash
# Generate average gradient distribution maps
python visualize_gradients.py --data_root data/replay_attack --split test --ckpt ckpt_mrcnn.pt --samples 256
```

## 🔬 Core Implementation Details

### MRCNN Architecture (Table 2 in paper)

The MRCNN model follows the paper's architecture exactly:

```python
# Conv1: 3x3(3->20), Conv2:4x4(20->30), Conv3:4x4(30->40)
# Conv4:3x3(40->50), Pool(2x2), Conv5:3x3(50->2), Pool(2x2)
# No padding (valid convs) to encourage smaller receptive fields
```

**Key Features**:
- **Fully-convolutional**: No FC layers, produces 2×n×n probability maps
- **Valid convolutions**: No padding to maintain spatial awareness
- **Local logits**: Each spatial cell produces {bona fide, spoof} logits

### Local Classification Loss (Eq. 4)

```python
class LocalClassificationLoss(nn.Module):
    """Sum of per-cell cross-entropy over the 2×n×n map"""
    def forward(self, local_logits, targets):
        # local_logits: Bx2xHxW
        # targets: B (0 for bona-fide, 1 for spoof)
        # Expand targets to HxW and compute CE at each location
        # Return sum of all spatial losses
```

**Implementation**: Targets are expanded from B×1 to B×H×W, then cross-entropy is computed at every spatial location and summed.

### Final Decision (Section 3.3)

```python
@staticmethod
def spatial_sum_logits(local_logits):
    """Sum over spatial grid to produce global 2-logit vector"""
    return local_logits.flatten(2).sum(dim=2)
```

**Process**: Local logits (B×2×H×W) are summed across spatial dimensions to produce global logits (B×2), then softmax/argmax is applied.

## 📊 Metrics & Evaluation

### Standard Metrics

- **HTER**: Half Total Error Rate = 0.5 × (FAR + FRR)
- **APCER**: Attack Presentation Classification Error Rate
- **BPCER**: Bona Fide Presentation Classification Error Rate  
- **ACER**: Average Classification Error Rate = 0.5 × (APCER + BPCER)

### Adversarial Robustness

- **FGSM**: Fast Gradient Sign Method (ε = 8/255)
- **DeepFool**: Iterative attack for minimal perturbation
- **Minimum Perturbation**: Average minimal perturbation amplitude (Eq. 3)
- **Evaluation**: Clean accuracy vs. adversarial accuracy

### Gradient Distribution

- **Visualization**: Average input-gradient magnitude maps
- **4×4 Block Analysis**: Block averages and top-25% distribution (Table 4)
- **Purpose**: Show MRCNN scatters gradients more broadly (Fig. 6 in paper)
- **Output**: `avg_grad_map.png` + block analysis tables

## 🎯 Paper Reproduction Mapping

| Paper Component | Implementation | File |
|----------------|----------------|------|
| **Fig. 4-5 (Architecture)** | `MRCNN` class | `models/mrcnn.py` |
| **Eq. 4 (Local Loss)** | `LocalClassificationLoss` | `losses.py` |
| **Section 3.3 (Decision)** | `spatial_sum_logits()` | `models/mrcnn.py` |
| **Table 1-3 (Baselines)** | `GlobalCNN` + occlusion | `models/cnn_baseline.py` |
| **Table 4 (Gradients)** | `visualize_gradients.py` | `visualize_gradients.py` |
| **Tables 5-6 (Robustness)** | `eval_adv.py` + `eval_minperturb.py` | `eval_adv.py` + `eval_minperturb.py` |

## ⚙️ Hyperparameters & Training

### Recommended Settings

- **Input size**: 128×128 (yields healthy n×n grid after valid convs)
- **Optimizer**: AdamW (lr=1e-3)
- **Batch size**: 64
- **Epochs**: 30
- **Augmentation**: Mild color jitter + flips (don't over-augment)

### Determinism

```python
set_seed(seed=1337, deterministic=True)
# Sets all random seeds + cudnn deterministic mode
```

### Occlusion Baseline

```python
def black_occ(x, max_size=10):
    # Random 6-10px black square per image during training
    # Note: Paper shows occlusion training can worsen HTER while modestly helping robustness
```

## 🔍 Advanced Usage

### Custom Datasets

Extend `BinaryFolderDataset` or implement your own protocol:

```python
class CustomDataset(Dataset):
    def __init__(self, protocol_file, root_dir):
        # Load official protocol splits (OULU-NPU, SiW, etc.)
        # Implement your data loading logic
```

### Model Modifications

```python
# Add attention mechanisms
class MRCNNWithAttention(MRCNN):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(...)
    
    def forward(self, x):
        # Your modifications
```

### Additional Attacks

```python
# Extend attacks.py
from torchattacks import PGD, CWL2

def make_attacker(name, net, **kwargs):
    if name == "pgd":
        return PGD(net, **kwargs)
    # ... existing code
```

## 📈 Expected Results

Based on the paper's Tables 1-7:

- **MRCNN** should achieve lower HTER/ACER than CNN baselines
- **Gradient maps** should show more scattered patterns for MRCNN (4×4 block analysis)
- **Adversarial robustness** should be higher for MRCNN (lower accuracy drop + higher minimum perturbation)
- **Occlusion baseline** may worsen HTER while modestly improving robustness (unlike MRCNN)

## 🐛 Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or input size
2. **Import errors**: Ensure `mrcnnpad` package is in Python path
3. **Data loading**: Check folder structure matches expected format
4. **torchattacks**: Install with `pip install torchattacks`

### Debug Mode

```bash
# Add verbose logging
python train.py --data_root data/... --verbose

# Check model output shapes
python -c "from mrcnnpad.models.mrcnn import MRCNN; m = MRCNN(); print(m(torch.randn(1,3,128,128)).shape)"
```

## 📚 References

- **Original Paper**: Ma et al., "A novel face presentation attack detection scheme based on multi-regional convolutional neural networks", Pattern Recognition Letters, 2020
- **Datasets**: Replay-Attack, OULU-NPU, SiW
- **Attacks**: FGSM, DeepFool (via torchattacks)

## 🤝 Contributing

This is a reproduction project. For improvements or bug fixes:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for research and educational purposes. Please cite the original paper if you use this code in your research.

---

**Note**: This implementation focuses on reproducing the core ideas of the paper. For exact numerical results, ensure you use the same datasets, protocols, and preprocessing as the original authors.
