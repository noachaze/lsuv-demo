# LSUV Initialization Demo (Deep Learning)

This repository provides a clear and reproducible demonstration of **LSUV (Layer-Sequential Unit-Variance) initialization**, based on the paper:

**All You Need Is a Good Init**  
Dmytro Mishkin, Jiri Matas — ICLR 2016

The goal of this project is educational: to understand how weight initialization affects signal propagation and training dynamics in deep neural networks.

---

# Project Objectives

- Explain why initialization is critical in deep learning  
- Demonstrate LSUV initialization step by step  
- Compare LSUV with standard initialization strategies  
- Provide a simple and reusable code demo  

---

# Repository Structure

```
lsuv-demo/
├── model.py
├── train_baseline.py
├── inspect_variance.py
├── lsuv.py
├── demo_lsuv.py
├── demo_he_vs_lsuv.py
├── train_compare.py
├── requirements.txt
└── README.md
```

---

# Model Description

We use a simple **MLP (Multi-Layer Perceptron)** trained on the MNIST dataset:

```
Input (28×28)
→ Flatten (784)
→ Linear(784 → 256) + ReLU
→ Linear(256 → 256) + ReLU
→ Linear(256 → 10)
```

The purpose is not to achieve state-of-the-art performance, but to clearly observe how initialization impacts signal propagation.

---

# LSUV Initialization

LSUV (Layer-Sequential Unit-Variance) is a data-driven initialization method:

1. Initialize weights using orthogonal matrices  
2. For each layer:
   - Run a forward pass on a mini-batch  
   - Measure the output variance  
   - Rescale weights to enforce variance ≈ 1  
3. Move to the next layer  

LSUV is performed **before training** and does **not** involve backpropagation.

---

# Installation

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# How to Run the Demos

# Baseline training

```bash
python train_baseline.py
```

---

# Inspect activation variances (no LSUV)

```bash
python inspect_variance.py
```

---

# LSUV before / after demonstration

```bash
python demo_lsuv.py
```

Typical output:

```
Before LSUV: {'fc1': 0.03, 'fc2': 0.008}
After LSUV:  {'fc1': 1.00, 'fc2': 1.00}
```

---

# Extension: He vs LSUV initialization

```bash
python demo_he_vs_lsuv.py
```

---

# Training comparison: Baseline vs LSUV

```bash
python train_compare.py
```

---

# Extension Summary

We extend the original LSUV method by comparing it to **He (Kaiming) initialization**, the standard choice for ReLU networks.

- He initialization relies on theoretical variance propagation assumptions  
- LSUV explicitly measures activations on real data  
- On simple tasks like MNIST, both approaches perform well  
- LSUV guarantees controlled signal propagation by construction  

---

# Key Takeaways

- Initialization strongly affects training dynamics  
- LSUV does not perform training  
- LSUV improves training stability by controlling activation variance  
- Data-driven initialization can partially replace heavier normalization techniques in some settings  

---

# Reference

Mishkin, D., Matas, J.  
**All You Need Is a Good Init**  
ICLR 2016
