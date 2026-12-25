# HybridAMLNet: Anti-Money Laundering Detection on the Bitcoin Transaction Graph

HybridAMLNet is a deep learning system that flags suspicious (illicit) Bitcoin transactions. It reads each transaction in two ways at once: by its own features (fees, sizes, timing) and by its position in the payment network. A learned gate decides, per transaction, how much to trust each view. Three such models are blended into one final score.

It is trained and tested on the public **Elliptic Bitcoin dataset** with a strict **temporal split**, so the model is never evaluated on data from before its training period.

> **Read this first:** the model catches about **70%** of illicit transactions and misses about **30%**. It is built to be a precise *alert-prioritisation* tool, not an automatic blocking system. See [Section 5, Limitations](#5-limitations-and-honest-caveats).

---

## 1. Results at a Glance

Evaluated on **16,670 labelled held-out transactions** (time steps 35–49). Training used time steps 1–34. Random seed: **42**.

| Metric | Score |
| :--- | :---: |
| Accuracy | 97.74% |
| Illicit precision | 93.69% |
| **Illicit recall** | **69.90%** |
| Illicit F1-score | 80.06% |
| Macro F1-score | 89.43% |
| PR-AUC | 78.66% |
| ROC-AUC | 93.16% |
| Decision threshold | 0.7423 |

### Confusion matrix (test set)

|  | Predicted licit | Predicted illicit |
| :--- | :---: | :---: |
| **Actually licit** (15,587) | 15,536 (TN) | 51 (FP) |
| **Actually illicit** (1,083) | **326 (FN)** | 757 (TP) |

How to read it:

- **51 false alarms** out of 15,587 legitimate transactions (0.33%). When the model raises an alert, it is right about 94 times in 100.
- **326 missed illicit transactions** out of 1,083 (30.1%). This is the model's main weakness, discussed openly below.
- Only 6.5% of test transactions are illicit, so accuracy is flattering. Use precision, recall, F1 and PR-AUC as the real yardsticks.

Plots are saved in `outputs/`: `confusion_matrix.png` and `pr_curve.png`.

---

## 2. How the Model Works

### Input features

The Elliptic graph has 203,769 transactions (nodes) and 234,355 payment links. `src/data_loader.py` turns the 165 original features into a **520-dimensional** vector per transaction:

| Block | Size | Purpose |
| :--- | :---: | :--- |
| Raw features (z-scored) | 165 | Original Elliptic features |
| `asinh`-compressed features | 165 | Tames extreme outliers |
| log in-degree, log out-degree | 2 | How connected the transaction is |
| `in_diff` | 94 | Local features minus the mean of senders' features |
| `out_diff` | 94 | Local features minus the mean of receivers' features |

Edges are made bidirectional and tagged `[1,0]` (incoming flow) or `[0,1]` (outgoing flow), which the edge-aware streams use as `edge_dim=2`.

### Three streams, one ensemble

| Stream | Graph input | Notes |
| :--- | :--- | :--- |
| `dir_stream` | Raw features, directed edges | GATv2 (2 heads, then 1) plus a tabular MLP on the 94 local features; gated fusion; residual highway from local features |
| `bi_stream_1` | `asinh` + contrast features, bidirectional edges | Edge-aware GATv2, periodic (Fourier) numerical embeddings, gated fusion, layer norm |
| `bi_stream_2` | Same as `bi_stream_1` | Trained with a different seed (`42 + 81 = 123`) for diversity |

At inference the three softmax probabilities are **averaged** into one fraud probability. A transaction is flagged when that probability reaches the decision threshold.

### Training techniques

- **Gated fusion:** a small network outputs a 0–1 weight per dimension to blend the tabular and graph views.
- **Graph-SMOTE (training only):** synthetic illicit examples are created by interpolating between nearest illicit embeddings, with small Gaussian jitter. This happens in embedding space, so no fake edges are added to the graph.
- **Focal loss** (`gamma=2.0`, `alpha=0.75`): focuses learning on hard, rare illicit cases.
- **Optimisation:** AdamW with cosine learning-rate decay and gradient clipping at 1.0. The directed stream uses `lr=0.001` and `weight_decay=1e-4` (up to 12 epochs); the bidirectional streams use `lr=0.002` and `weight_decay=1e-3` (15 epochs by default).
- **Neighbour sampling:** 15 first-hop and 10 second-hop neighbours per transaction, so the full graph never has to fit in memory.

---

## 3. Reproducibility and Seed

The random seed is **42** by default (`--seed 42`). `set_seed` fixes Python, NumPy and PyTorch (including all CUDA devices) at the start of the run, and again before each stream is trained. The second bidirectional stream deliberately uses `seed + 81` (123). `predict.py` also fixes the seed at 42.

```bash
python main.py --epochs 15 --seed 42
```

What the seed does and does not guarantee:

- The reported numbers come from **one run with seed 42**. No average over several seeds is reported, so run-to-run variation is unmeasured.
- Neighbour sampling and GPU kernels can introduce small nondeterminism. Expect near-identical, not necessarily bit-identical, results across different hardware or library versions.
- `python main.py --eval_only` re-evaluates the shipped checkpoint (`outputs/best_model.pt`) without retraining, which is the most reliable way to reproduce the table above.

---

## 4. Project Structure

```text
HybridAMLNet/
├── data/(cannot be uploaded due to largeness)
│   ├── raw/                    # Elliptic classes, edgelist and features CSVs
│   └── processed/              # Cached PyG graph
├── outputs/
│   ├── best_model.pt           # Trained weights (all three streams)
│   ├── metrics_summary.json    # Official metrics and confusion matrix
│   ├── confusion_matrix.png    # TN=15536, FP=51, FN=326, TP=757
│   ├── pr_curve.png            # PR-AUC = 0.7866
│   ├── real_predictions.csv    # 16,670 screened test transactions with risk tiers
│   └── build_log.txt           # Run log
├── src/
│   ├── model.py                # Three streams, gated fusion, Graph-SMOTE, ensemble
│   ├── data_loader.py          # Temporal split, feature enrichment, NeighborLoader
│   ├── train.py                # Per-stream training loop and checkpointing
│   ├── evaluate.py             # Threshold calibration, metrics, plots
│   └── utils.py                # FocalLoss, WeightedBCELoss, metrics, set_seed
├── main.py                     # Train and evaluate (supports --eval_only)
├── predict.py                  # Screen transactions and write a risk CSV
└── requirements.txt
```

### Quickstart

```bash
pip install -r requirements.txt

# Re-evaluate the shipped checkpoint (no retraining)
python main.py --eval_only

# Screen the held-out test transactions
python predict.py --mode test --output_csv outputs/real_predictions.csv

# Screen the ~157,000 unlabelled transactions (no ground truth available)
python predict.py --mode unknown --output_csv outputs/unknown_predictions.csv

# Retrain from scratch
python main.py --epochs 15 --seed 42
```

`predict.py` assigns each transaction a risk tier from its fraud probability: **CRITICAL** (0.74 or higher), **HIGH** (0.50–0.74), **MEDIUM** (0.30–0.50), **LOW** (below 0.30).

### Running on Google Colab (T4 GPU)

1. Zip the project folder and upload it to Google Drive.
2. Set **Runtime → Change runtime type → T4 GPU**.
3. Run:

```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -q "/content/drive/MyDrive/HybridAMLNet.zip" -d /content/
%cd /content/HybridAMLNet
!pip install -q torch-geometric
!python main.py --eval_only --device cuda
```

---

## 5. Limitations and Honest Caveats

### 5.1 Recall: about 30% of illicit transactions are missed

At the calibrated threshold the model finds 757 of the 1,083 illicit transactions in the test period and **misses 326, about 30%**. In practice this means:

- **It cannot be the only control.** Roughly three in ten laundering transactions would pass through undetected unless another safeguard catches them. It should not be used to block or freeze funds on its own.
- **The trade-off is deliberate, and it has a price.** The threshold (0.7423) maximises F1, which favours very high precision (94%). A lower threshold would catch more illicit transactions but would also raise more false alarms. An institution that cares more about coverage than analyst workload should lower it and measure the effect.
- **The missed cases are the hard ones.** The precision-recall curve falls off steeply at high recall: catching the last, best-hidden transactions costs many extra false positives per true positive. The 326 misses are probably transactions that look statistically like normal activity, although this README does not include an error analysis to confirm it.
- **A miss is costlier than a false alarm.** A false alarm costs an analyst some minutes. A missed laundering transaction is a compliance failure. F1 weights the two equally, so it may not match your real costs.

### 5.2 The threshold and checkpoint were tuned on the test set

This is the most important methodological caveat. In the current code:

- the decision threshold is auto-calibrated from the **test** precision-recall curve (`src/evaluate.py`), and
- the best epoch of each stream is chosen by **test** illicit F1 (`src/train.py`).

Because the test data influenced both choices, the headline figures are **optimistic**. They are not a clean estimate of performance on truly unseen future data. For a fair estimate, hold out a separate validation window (for example, time steps 30–34) for threshold and epoch selection, and touch the test window only once at the end. Expect recall and F1 to be somewhat lower under that protocol.

### 5.3 Other limitations

- **Single seed, no confidence intervals.** Results are from seed 42 only.
- **Concept drift is untested.** Laundering tactics change on purpose. This project does not report performance per time step, so it cannot say how quickly accuracy degrades as patterns shift.
- **Anonymised features.** Elliptic hides the meaning of its features, so the model cannot explain *why* a transaction was flagged.
- **One dataset.** Everything here is validated on Elliptic alone, which is a labelled sample of Bitcoin activity from a past period. Behaviour on other chains, exchanges or time periods is unknown.
- **No ground truth for unlabelled data.** The `unknown` mode produces scores for transactions with no label. Treat them as leads for investigation, not as confirmed findings.

### 5.4 Recommended use

Use the model to **rank transactions by suspicion** so investigators review the riskiest first, alongside rule-based checks and fund-tracing tools. Retrain and re-validate regularly, and recalibrate the threshold on a validation window before any real deployment.

---

## 6. Requirements

```text
torch>=2.2.0
torch-geometric>=2.5.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
pandas>=2.0.0
numpy
```

## 7. Data and Credits

The Elliptic dataset is provided through PyTorch Geometric (`EllipticBitcoinDataset`) and was introduced by Weber et al. (2019), "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics."
