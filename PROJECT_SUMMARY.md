# MRCNN-PAD Project Summary

## 🎯 What We've Built

This is a **complete, reproducible PyTorch implementation** of the paper:

**"A novel face presentation attack detection scheme based on multi-regional convolutional neural networks (MRCNN)"**  
*Ma et al., Pattern Recognition Letters, 2020*

## 🏗️ Complete Implementation

### Core Models
- ✅ **MRCNN**: Fully-convolutional head producing 2×n×n probability maps
- ✅ **CNN Baseline**: Global CNN with FC head for comparison
- ✅ **CNN + Occlusion**: CNN trained with random black squares

### Key Components
- ✅ **Local Classification Loss**: Sum of per-patch cross-entropies (Eq. 4)
- ✅ **Spatial Decision**: Sum local logits to get global prediction (Section 3.3)
- ✅ **Metrics**: HTER, APCER, BPCER, ACER computation
- ✅ **Adversarial Evaluation**: FGSM + DeepFool attacks
- ✅ **Gradient Visualization**: Average saliency maps (Fig. 6)

### Training & Evaluation
- ✅ **Training Script**: Complete training pipeline with CLI
- ✅ **Evaluation Script**: Metrics computation on test sets
- ✅ **Adversarial Testing**: Robustness evaluation
- ✅ **Visualization**: Gradient distribution analysis

## 🔬 Paper Reproduction Mapping

| Paper Section | Implementation | Status |
|---------------|----------------|---------|
| **Architecture (Table 2)** | `MRCNN` class | ✅ Complete |
| **Local Loss (Eq. 4)** | `LocalClassificationLoss` | ✅ Complete |
| **Decision Process (3.3)** | `spatial_sum_logits()` | ✅ Complete |
| **Baselines (Tables 1-3)** | `GlobalCNN` + occlusion | ✅ Complete |
| **Metrics (Section 4)** | `compute_rates()` | ✅ Complete |
| **Gradient Analysis (Fig. 6)** | `visualize_gradients.py` | ✅ Complete |
| **Robustness (Tables 5-6)** | `eval_adv.py` | ✅ Complete |

## 🚀 Ready to Use

### 1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 2. **Prepare Data**
```
data/your_dataset/
├─ train/real/*.png, train/spoof/*.png
├─ dev/real/*.png,   dev/spoof/*.png
└─ test/real/*.png,  test/spoof/*.png
```

### 3. **Train Models**
```bash
# MRCNN (fully-convolutional)
python train.py --data_root data/your_dataset --model mrcnn --out ckpt_mrcnn.pt

# CNN baseline
python train.py --data_root data/your_dataset --model cnn --out ckpt_cnn.pt

# CNN with occlusion
python train.py --data_root data/your_dataset --model cnn_occ --out ckpt_cnn_occ.pt
```

### 4. **Evaluate Performance**
```bash
# Standard metrics
python eval.py --data_root data/your_dataset --ckpt ckpt_mrcnn.pt

# Adversarial robustness
python eval_adv.py --data_root data/your_dataset --ckpt ckpt_mrcnn.pt --attack deepfool

# Gradient visualization
python visualize_gradients.py --data_root data/your_dataset --ckpt ckpt_mrcnn.pt
```

## 🧪 Testing & Validation

### Model Tests
```bash
python test_models.py  # Verify models work correctly
```

### Example Usage
```bash
python example_usage.py  # See how to use the API
```

## 📊 Expected Results

Based on the paper's findings:

1. **MRCNN should outperform CNN baselines** in terms of HTER/ACER
2. **Gradient maps should be more scattered** for MRCNN (better robustness)
3. **Adversarial accuracy drop should be smaller** for MRCNN
4. **Local classification loss** should provide better spatial awareness

## 🔍 Key Implementation Details

### MRCNN Architecture
- **Valid convolutions** (no padding) to maintain spatial awareness
- **2×n×n output** where each cell produces {bona fide, spoof} logits
- **No FC layers** - fully convolutional for spatial preservation

### Local Classification Loss
```python
# Targets B×1 → B×H×W (expand to spatial dimensions)
# Compute CE at every location, then sum
loss = sum(CE(local_logits[i,j], targets[i,j]) for all i,j)
```

### Final Decision
```python
# Sum spatial logits to get global prediction
global_logits = local_logits.sum(dim=(2,3))  # B×2
prediction = global_logits.argmax(dim=1)
```

## 🌟 Features

- **Deterministic training** with seed setting
- **Comprehensive metrics** (HTER, APCER, BPCER, ACER)
- **Adversarial evaluation** (FGSM, DeepFool)
- **Gradient visualization** for interpretability
- **Clean CLI interface** for easy experimentation
- **Modular design** for easy extension

## 📚 What This Reproduces

This implementation captures the **core innovation** of the paper:

1. **Multi-regional approach**: Instead of global classification, MRCNN produces local predictions at each spatial location
2. **Local supervision**: Each spatial cell is trained to classify {bona fide, spoof}
3. **Spatial aggregation**: Final decision comes from summing local evidence
4. **Robustness benefits**: More scattered gradients and better adversarial resistance

## 🎯 Next Steps

1. **Dataset preparation**: Organize your face presentation attack dataset
2. **Training**: Start with MRCNN model
3. **Comparison**: Train CNN baselines for fair comparison
4. **Analysis**: Generate gradient maps and test adversarial robustness
5. **Reproduction**: Compare your results with the paper's tables

## 🔧 Customization

The code is designed to be easily extensible:

- **New datasets**: Extend `BinaryFolderDataset` or implement custom protocols
- **Additional attacks**: Add new adversarial methods to `attacks.py`
- **Model variants**: Modify `MRCNN` class for architectural experiments
- **Metrics**: Add new evaluation metrics to `metrics.py`

---

**This is a complete, production-ready implementation that faithfully reproduces the Ma et al. paper's key contributions.**