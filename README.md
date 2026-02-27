# Optimization-of-Cochlear-Implant
AI-Based Analysis and Optimization of Cochlear-Implant–Inspired Speech Encoding

Abstract

This project will analyze cochlear-implant-inspired speech encoding and aims to optimize it to
improve speech intelligibility while staying physiologically and hardware realistic. We will build a
controlled evaluation framework that compares four encoding strategies: a high-resolution
normal-hearing reference, a standard clinical CI simulator, an optimized classical encoder
(parameters to be tuned using derivative-free search such as Bayesian optimization), and a fully
differentiable end-to-end AI encoder (trained with gradient-based methods); using a single frozen
deep-learning "objective listener" for fair comparison. The analysis will quantify how much spectral
and temporal speech information is lost by CI-style processing, and the planned optimization will
search for encoding changes (adaptive channel placement, envelope settings, compression curves,
and learned mappings) that recover intelligibility without violating practical constraints like
stimulation energy, temporal smoothness, and electrode sparsity. The outcome will be interpretable,
implementation-aware recommendations for future cochlear-implant processors.

# How to run

- pip install -r requirements.txt

check that you have TIMT dataset available, and set all the data paths as per your environment

prepare data for training & pipeline 1
- cd src
- python p1_processing.py

verify using
- cd tests 
- python test_img.py

train
- cd src 
- python train_ctc.py

data analysis (check which featues contribute to weights)
- cd src
- python data_analysis.py

test (complete pipeline 1)
- cd tests
- python test_p1.py

prepare data for pipeline 2
- cd src
- python p2_processing.py

test (complete pipeline 2)
- cd tests
- python test_p2.py

compare results of P1 & P2
- cd tests
- python compare_1vs2.py