# Capsule Networks vs Convolutional Neural Networks on MNIST

This mini-project explores and compares the performance of **Capsule Networks (CapsNets)** and **traditional Convolutional Neural Networks (CNNs)** on the **MNIST handwritten digit classification task**. The goal is to evaluate how capsule-based architectures handle spatial hierarchies and transformations compared to standard convolutional models.

---

## 📘 Overview

The project implements two separate deep learning models:
1. **CNN** – a standard convolutional neural network for digit classification.  
2. **CapsNet** – a capsule-based architecture inspired by *Sabour et al., 2017 (Dynamic Routing Between Capsules)*.

Both models are trained and evaluated on the **MNIST** dataset using PyTorch. Training metrics and plots are generated to visualize and compare model performance.

---

## 📁 Project Structure

```.
├── .gitignore
├── capsNet_MINIST.py               # Main script for training/testing the CapsNet
├── capsNets.py                     # Capsule Network architecture definition
├── cnn_MINIST.py                   # Main script for training/testing the CNN
├── cnn_capsnets_plot_minist.py     # Script for plotting and comparing metrics
├── analysis_plots_2025-11-07_18-08-48/
│   ├── train_acc_vs_epoch.png
│   ├── train_loss_vs_epoch.png
│   ├── val_acc_vs_epoch.png
│   ├── val_loss_vs_epoch.png
│   └── batch_time_comparison.png
└── runs/
    ├── capsnet_mnist_*/            # Checkpoints and metrics for CapsNet
    └── cnn_mnist_*/                # Checkpoints and metrics for CNN
```

---

## 📊 Results and Insights

The project provides a direct comparison between CNN and CapsNet in terms of:
- **Training and validation accuracy**
- **Loss evolution**
- **Computation time per batch**

---

## 🧠 References

- Sabour, S., Frosst, N., & Hinton, G. E. (2017). *Dynamic Routing Between Capsules*.  
  [NeurIPS 2017](https://papers.nips.cc/paper/2017/hash/2cad8fa47bbef282badbb8de5374b894-Abstract.html)
