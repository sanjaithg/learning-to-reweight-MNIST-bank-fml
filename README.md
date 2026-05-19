# Learning to Reweight Examples for Robust Deep Learning
### Reproduction — FML Bonus Assignment

Ren, Zeng, Yang, Urtasun. *Learning to Reweight Examples for Robust Deep Learning.* ICML 2018.

---

## Repository Layout

```
final/
├── nb1_mnist.ipynb      MNIST 4-vs-9   (LeNet, class imbalance + noise)
├── nb2_thyroid.ipynb    Thyroid UCI    (MLP, 3-class native imbalance)
├── nb3_bank.ipynb       Bank Marketing (MLP, binary 88:12 imbalance)
├── src/                 shared implementation
│   ├── l2rw.py          Algorithm 1 (Ren et al. §3.3, eqs. 7–9)
│   ├── models.py        LeNet + configurable MLP
│   ├── data.py          dataset loaders
│   ├── noise.py         UniformFlip + BackgroundFlip injection
│   ├── splits.py        stratified split + val verification
│   ├── metrics.py       eval_metrics (accuracy, F1-macro, AUC-ROC)
│   ├── baselines.py     PLAIN, RANDOM, PROPORTION, RESAMPLE, HARDMINING
│   ├── classical.py     LR / GBoost+AdaBoost / SVM
│   ├── tuning.py        Optuna study runner
│   ├── viz.py           figure functions
│   └── runners.py       high-level training orchestration
├── images/
│   ├── mnist/           figures from nb1
│   ├── thyroid/         figures from nb2
│   └── bank/            figures from nb3
├── results/
│   ├── mnist/           results.csv + optuna_study.json from nb1
│   ├── thyroid/         results from nb2
│   └── bank/            results from nb3
└── requirements.txt
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Open each notebook in Jupyter from inside the `final/` directory:

```bash
cd final/
jupyter notebook nb1_mnist.ipynb   # ~20 min CPU
jupyter notebook nb2_thyroid.ipynb # ~8  min CPU
jupyter notebook nb3_bank.ipynb    # ~12 min CPU
```

Each notebook is fully self-contained: loads data, runs Optuna tuning, trains all methods, generates figures, and verifies paper claims.

## Algorithm

L2RW assigns a per-example weight at each training step by measuring how each training example's gradient aligns with the clean validation loss signal. High alignment → up-weighted; misalignment (noise/wrong label) → zero weight.

**Verified on MNIST BackgroundFlip 40%:**
- L2RW accuracy: 93.4% vs Baseline: 50.7%
- Weight separation (clean/noisy): 3.73×
- Noisy examples at zero weight: 71.5%
