# Optimization-of-Cochlear-Implant
AI-Based Analysis and Optimization of Cochlear-Implant–Inspired Speech Encoding

## Abstract

This project analyzes cochlear-implant-inspired speech encoding and aims to optimize it to improve speech intelligibility while staying physiologically and hardware realistic. We build a controlled evaluation framework that compares four encoding strategies:
1. **Pipeline 1 (P1)**: A high-resolution normal-hearing reference.
2. **Pipeline 2 (P2)**: A standard clinical Cochlear Implant (CI) simulator.
3. **Pipeline 3 (P3)**: An optimized classical CI encoder (parameters tuned using derivative-free Bayesian optimization via Optuna).
4. **Pipeline 4 (P4)**: A fully differentiable end-to-end AI encoder (trained with gradient-based methods).

We use a single frozen deep-learning "objective listener" (CNN+BiLSTM+CTC) for a fair, direct comparison across all pipelines. The framework quantifies speech information loss and searches for encoding improvements (adaptive channels, optimized envelope cutoffs, and learned dynamic range compression) that recover intelligibility under practical constraints.

---

## Installation & Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Verify that the **TIMIT** dataset is available in the root directory:
   ```text
   TIMIT/
     ├── TRAIN/
     └── TEST/
   ```

All scripts should preferably be run using `py -3.12`.

---

## Execution Guide

### 1. Listener Pre-Training & Pipeline 1 (Normal Hearing)
- **Prepare Features**:
  ```bash
  py -3.12 src/p1_processing.py
  ```
- **Verify Features**:
  ```bash
  py -3.12 tests/test_img.py
  ```
- **Train Objective Listener**:
  ```bash
  py -3.12 src/train_ctc.py
  ```
- **Analyze Data & Weights**:
  ```bash
  py -3.12 src/data_analysis.py
  ```
- **Evaluate Pipeline 1**:
  ```bash
  py -3.12 tests/test_p1.py
  ```

### 2. Pipeline 2 (Baseline Clinical CI Simulator)
- **Prepare CI-Encoded Features**:
  ```bash
  py -3.12 src/p2_processing.py
  ```
- **Evaluate Pipeline 2**:
  ```bash
  py -3.12 tests/test_p2.py
  ```

### 3. Pipeline 3 (Optimized Classical CI Encoder)
- **Run Bayesian Optimization Study** (Tune CI parameters using Optuna):
  ```bash
  py -3.12 src/bayesian_optimize.py
  ```
- **Prepare Optimized CI Features** (Using best-found parameters):
  ```bash
  py -3.12 src/p3_processing.py
  ```
- **Evaluate Pipeline 3**:
  ```bash
  py -3.12 tests/test_p3.py
  ```

### 4. Pipeline 4 (Differentiable End-to-End AI CI Encoder)
- **Train Differentiable AI Encoder**:
  ```bash
  py -3.12 src/p4_processing.py --mode train
  ```
- **Evaluate Pipeline 4** (Fixed and Random Carriers):
  ```bash
  py -3.12 src/p4_processing.py --mode eval
  ```

---

## Comparison & Reporting

Run the comparative analysis scripts to align performance across all pipelines and generate summary reports/figures:

- **Signal and Envelope Level Analysis** (P1 vs P2 vs P3):
  ```bash
  py -3.12 src/compare_pipelines.py
  ```
  *Outputs generated in `results/p3/` (box plots, electrodograms, correlation bar charts).*

- **ASR Intelligibility Metric Comparison** (P1 vs P2 vs P3):
  ```bash
  py -3.12 tests/compare_all_pipelines.py
  ```
  *Saves summary table to `results/p3/asr_pipeline_comparison.png`.*

- **Full Performance Comparison** (P1 vs P2 vs P3 vs P4):
  ```bash
  py -3.12 src/compare_p4.py
  ```
  *Produces full ASR summary charts and tables in `results/p4/`.*

_____
---
