# Uncertainty-Aware Image Classification on CIFAR-10 and CIFAR-100

**CNN vs MC Dropout vs Deep Ensembles: calibration, OOD detection, selective prediction and robustness to corruptions**

AI semester project, PUCIT, University of the Punjab. Two experiments with the same pipeline (10 classes and 100 classes), each reproducible from one notebook on a free Kaggle T4 GPU. The full write-up is in [`report/`](report/).

## Question

A classifier that is 94% accurate is only trustworthy if its confidence is. This project compares three ways of getting uncertainty from the same ResNet-18 and asks: **is the extra compute of MC Dropout or an ensemble worth it, compared with a free post-hoc fix (temperature scaling), and does the answer change when the task gets harder?**

| Method | What it is | Test-time cost |
|---|---|---|
| CNN | plain ResNet-18 | 1 pass |
| CNN + TS | same net, logits divided by a temperature fitted on a held-out split | 1 pass |
| MC Dropout | dropout kept on at test time, 30 stochastic passes averaged | 30 passes |
| Deep Ensemble | 5 independently trained CNNs averaged | 5 passes |

Metrics: ECE, NLL, Brier, reliability diagrams; AUROC / AUPR / FPR@95 using predictive entropy and mutual information; accuracy-vs-coverage and AURC for selective prediction; calibration under five image corruptions at three severities. CNN rows are mean ± std over 5 seeds.

| | CIFAR-10 | CIFAR-100 |
|---|---|---|
| In-distribution | CIFAR-10 (45k train / 5k val / 10k test) | CIFAR-100 (45k train / 5k val / 10k test) |
| OOD sets (10k images each) | SVHN (far), CIFAR-100 (near) | SVHN (far), CIFAR-10 (near) |
| Training | 30 epochs, about 6.7 min per network | 40 epochs, about 10 min per network |

## Results at a glance

| | CIFAR-10 | CIFAR-100 |
|---|---|---|
| CNN accuracy (5 seeds) | 93.6% | 75.3% (top-5 93.4%) |
| Ensemble accuracy | 94.6% (+1.0) | 78.5% (+3.3) |
| ECE: CNN / CNN + TS / MC Dropout / Ensemble | 0.028 / 0.007 / 0.023 / 0.006 | 0.089 / 0.025 / 0.051 / 0.017 |
| NLL: CNN + TS / MC Dropout / Ensemble | 0.193 / 0.209 / 0.158 | 0.907 / 0.885 / 0.766 |
| SVHN AUROC (entropy): CNN / Ensemble | 0.943 / 0.955 | 0.825 / 0.849 |
| Near-OOD AUROC (entropy): CNN / Ensemble | 0.882 / 0.901 | 0.775 / 0.802 |
| Accuracy at 80% coverage: CNN / Ensemble | 99.1% / 99.5% | 85.2% / 87.9% |
| Accuracy at corruption severity 3 (CNN) | 42% | 22% |
| Inference time, 10k images: CNN / MC Dropout / Ensemble | 0.8 s / 24.7 s / 4.1 s | 1.0 s / 30.4 s / 5.0 s |

![CIFAR-10 reliability diagrams](cifar10/results/reliability.png)
![CIFAR-100 reliability diagrams](cifar100/results/reliability.png)

## What stayed the same on both datasets

- The ensemble is the best method overall, at about 5x the training and inference cost; MC Dropout costs about 30x at inference.
- Temperature scaling cuts ECE by about three quarters (75% / 72%) at zero extra cost, with a fitted temperature of about 1.4.
- Temperature scaling does not help selective prediction (AURC gets slightly worse): it fixes confidence values, not the ranking of uncertain images.
- MC Dropout plateaus at about 10 passes; 3 to 4 ensemble members give most of the calibration gain.

## What changed between 10 and 100 classes

1. **Temperature scaling stopped being enough.** On CIFAR-10 it nearly matched the ensemble (ECE 0.0068 vs 0.0059); on CIFAR-100 the ensemble is clearly better (0.0174 vs 0.0251, and NLL 0.766 vs 0.907).
2. **MC Dropout became useful.** It cut ECE by 43% (17% on CIFAR-10) and beats temperature scaling on NLL and Brier, but is still far behind the ensemble. Its dropout rates were not tuned, so this describes this setup, not MC Dropout in general.
3. **The ensemble's accuracy gain is bigger and does not plateau** (+3.3 points, still rising at 5 members; on CIFAR-10 it stopped at 4).
4. **OOD detection is much harder.** SVHN AUROC falls from about 0.95 to about 0.80 to 0.85, with a seed spread of about ±0.025, so the CNN, CNN + TS, MC Dropout and ensemble cannot be ranked on SVHN. Only the ensemble's near-OOD advantage is clear.
5. **Mutual information vs entropy is mixed.** MC Dropout's MI beat its entropy on CIFAR-100 SVHN; the ensemble's MI was worse than entropy on both datasets.
6. **Abstaining helps much less.** Rejecting the 20% most uncertain images lifts accuracy to about 85 to 88% on CIFAR-100, against about 99% on CIFAR-10.
7. **Under corruptions, temperature scaling was the stronger fix on CIFAR-100.** At severity 3 the CNN with temperature scaling (ECE 0.255) beats the raw ensemble (0.276); on CIFAR-10 it was the reverse (0.316 vs 0.272).

These are observations about this setup; the reasons are not tested.

![CIFAR-10 ablation](cifar10/results/ablation.png)
![CIFAR-100 ablation](cifar100/results/ablation.png)

![CIFAR-10 corruptions](cifar10/results/shift.png)
![CIFAR-100 corruptions](cifar100/results/shift.png)

## Real photos

Each notebook ends with a cell that runs all four methods on any photo and prints prediction, confidence, entropy, mutual information and an ANSWER / ABSTAIN decision (the threshold is set on clean test images). Findings from 7 (CIFAR-10) and 5 (CIFAR-100) photos are anecdotal, but one lesson is clear: a single-label softmax classifier cannot say "none of these" or "both", so it answered some out-of-class photos (a pickup truck, a cat-and-dog photo, a ship under CIFAR-100) with high confidence. Abstention does not remove all confident errors.

## Repo layout

```
.
├── README.md
├── cifar10/
│   ├── uncertainty_cifar10.ipynb    # full experiment, executed outputs included
│   └── results/                     # CSV tables and PNG figures
├── cifar100/
│   ├── uncertainty_cifar100.ipynb
│   └── results/
├── report/                          # combined project report (PDF and Word)
├── requirements.txt
└── LICENSE
```

## Reproduce

1. Create a Kaggle notebook, upload one of the notebooks, set **Accelerator = GPU T4** and **Internet = On**.
2. Set `QUICK = True` in the first code cell for a few-minute smoke test, then `QUICK = False` and run all cells.
3. Datasets download automatically. Finished models are checkpointed, so an interrupted run resumes.
4. Outputs (CSV tables and PNG figures) are written to `results/` (`results_c100/` for CIFAR-100 on Kaggle; rename it to `results`).

Total training time: about 40 minutes (CIFAR-10) and about 61 minutes (CIFAR-100) for the six networks each. To run elsewhere you need an NVIDIA GPU and `pip install -r requirements.txt`.

## Limitations

- Two datasets, one architecture and one training schedule per dataset.
- MC Dropout dropout rates and placement were not tuned and are the same on both datasets.
- MC Dropout and the ensemble are single runs without confidence intervals; ablations and corruption experiments use the seed-0 CNN and the first m ensemble members.
- Distribution shift is tested only with five synthetic corruptions at three severities (no natural shift), averaged over corruption types.
- The real-photo tests are small and anecdotal; two CIFAR-100 photos could not be downloaded (HTTP 429).
- CIFAR-10 as the CIFAR-100 near-OOD set shares related concepts with the in-distribution classes.

## References

- Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
- Gal and Ghahramani, *Dropout as a Bayesian Approximation*, ICML 2016.
- Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*, NeurIPS 2017.
- Ovadia et al., *Can You Trust Your Model's Uncertainty?*, NeurIPS 2019.
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
