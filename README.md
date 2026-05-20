# Learning to Reweight Examples for Robust Deep Learning
### FML Bonus Assignment

Reproduction of **Ren, Zeng, Yang, & Urtasun.** *Learning to Reweight Examples for Robust Deep Learning.* ICML 2018.

**Author:** Sanjaith G. (ED23B055), IIT Madras &mdash; `ed23b055@smail.iitm.ac.in`

- **Report:** [`report/final_1.pdf`](report/final_1.pdf)
- **Video walkthrough:** [Google Drive](https://drive.google.com/drive/folders/15obWQ4m5dixJ07ztmYw-uQNEtIyL2Y1x?usp=sharing)
- **GitHub:** [sanjaithg/learning-to-reweight-MNIST-bank-fml](https://github.com/sanjaithg/learning-to-reweight-MNIST-bank-fml)

---

## What this implements

L2RW assigns a per-example weight at each training step by measuring how each training example's gradient aligns with the loss signal from a small clean validation set. Examples whose gradient agrees with the validation direction get up-weighted; misaligned (noisy / wrong-label) examples get pushed to zero. The same mechanism handles class imbalance and label noise simultaneously, with no extra hyperparameters.

Reproduced on two datasets:

| Dataset | Type | Setting |
|---|---|---|
| **MNIST 4-vs-9** | image (LeNet-5) | synthetic imbalance + label noise injection |
| **Bank Marketing UCI** | tabular (MLP) | native 88:12 imbalance, optional BackgroundFlip noise |

---

## Repository Layout

```
FML_Bonus_Assignment/
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/                       # shared implementation (importable package)
│   ├── l2rw.py                # Algorithm 1 (Ren et al. §3.3, eqs 7–9)
│   ├── models.py              # LeNet-5 + configurable MLP
│   ├── data.py                # MNIST + Bank loaders, splits
│   ├── noise.py               # UniformFlip + BackgroundFlip label corruption
│   ├── splits.py              # stratified split + clean-val verification
│   ├── metrics.py             # accuracy / F1-macro / recall-macro / AUC
│   ├── baselines.py           # BASELINE, RANDOM, PROPORTION, RESAMPLE, HARDMINING
│   ├── classical.py           # LR (plain/balanced/SMOTE), GradBoost, AdaBoost, SVM
│   ├── tuning.py              # Optuna study runner
│   ├── viz.py                 # figure-generation helpers
│   └── runners.py             # high-level training orchestration
│
├── notebooks/
│   ├── nb1_mnist.ipynb        # MNIST 4-vs-9: imbalance, noise, combined stress (~20 min CPU)
│   └── nb2_bank.ipynb         # Bank Marketing: native imbalance + BackgroundFlip (~12 min CPU)
│
├── data/                      # torchvision caches MNIST here (gitignored)
│
├── images/                    # generated figures (used by both notebooks and report)
│   ├── mnist/                 # fig1_imbalance_error, fig2_noise_*, fig3_weight_histogram, ...
│   └── bank/                  # fig3_weight_histogram, fig6_confusion_matrices, ...
│
├── results/                   # CSV dumps + Optuna study JSONs
│   ├── mnist/                 # results.csv, optuna_study.json
│   └── bank/                  # results.csv, optuna_study.json
│
└── report/
    ├── final_1.tex            # report source (Overleaf-ready, self-contained)
    ├── final_1.pdf            # final compiled report
    └── images/                # figures copied here for Overleaf upload
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

CPU is sufficient. The notebooks were run end-to-end on an 8-core laptop without a GPU.

---

## Running

```bash
cd notebooks/
jupyter notebook nb1_mnist.ipynb   # MNIST 4-vs-9
jupyter notebook nb2_bank.ipynb    # Bank Marketing
```

Each notebook is self-contained: it loads data, runs the Optuna search, trains every method, regenerates the figures in `images/<dataset>/`, and writes a row-per-run CSV into `results/<dataset>/`.

---

## Key results

**MNIST 4-vs-9, combined stress (95% imbalance + 30% uniform noise):**

| Method | Accuracy | F1-macro | Recall-macro |
|---|---:|---:|---:|
| BASELINE | 0.507 | 0.336 | 0.500 |
| RESAMPLE | 0.667 | 0.628 | 0.663 |
| PROPORTION | 0.796 | 0.794 | 0.797 |
| **L2RW** | **0.892** | **0.892** | **0.892** |

**Bank Marketing, BackgroundFlip 40%:**

| Method | F1-macro | Recall-macro |
|---|---:|---:|
| BASELINE (predicts all "no") | 0.469 | 0.500 |
| RESAMPLE | 0.595 | 0.637 |
| PROPORTION | 0.590 | 0.653 |
| **L2RW** | **0.556** | **0.653** |

**Verified claims from the paper:**

- Weight separation (clean / noisy mean weight) on MNIST BackgroundFlip: **3.73×**
- Fraction of noisy examples at exactly zero weight: **71.5%**
- Validation set size needed: **~15 images per class** is enough (paper §4.3)

See [`report/final_1.pdf`](report/final_1.pdf) for the full write-up, plots, and discussion.

---

## Algorithm at a glance

The L2RW outer step (per training mini-batch) implemented in [`src/l2rw.py`](src/l2rw.py):

1. Initialise per-example weights `ε = 0`, `requires_grad=True`
2. Compute training loss `L_f(θ, ε) = Σᵢ εᵢ · CE(model(xᵢ), yᵢ)`
3. Virtual SGD step: `θ̂ = θ − α ∇_θ L_f`  *(with `create_graph=True`)*
4. Evaluate clean-validation loss `L_g(θ̂)`
5. Meta-gradient `∂L_g / ∂ε`, clamp, normalise → batch weights `w`
6. Take the actual SGD step using the reweighted loss `Σᵢ wᵢ · CE(model(xᵢ), yᵢ)`

The second-order derivative is what makes it cost roughly **3× a plain SGD step**.

---

## References

[1] Ren, M., Zeng, W., Yang, B., & Urtasun, R. (2018). *Learning to reweight examples for robust deep learning.* ICML 2018.

[2] Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). *Understanding deep learning requires rethinking generalization.* ICLR 2017.

[3] Moro, S., Cortez, P., & Rita, P. (2014). *A data-driven approach to predict the success of bank telemarketing.* Decision Support Systems 62, 22–31.

[4] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). *Gradient-based learning applied to document recognition.* Proceedings of the IEEE 86(11), 2278–2324.
