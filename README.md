[README.md](https://github.com/user-attachments/files/35766071/README.md)
<div align="center">

# Scalable and Privacy Aware Intrusion Detection for IoT Networks Using Federated Graph Learning

**FedGraph-IDS: federated graph learning for binary intrusion detection in heterogeneous IoT networks**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch%20Geometric-2.8-3C2179)](https://pyg.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IoT--2023-0A7E8C)](https://www.unb.ca/cic/datasets/iotdataset-2023.html)
[![Colab](https://img.shields.io/badge/Run%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![Reproducible](https://img.shields.io/badge/results-fully%20regenerated%20by%20code-2EA44F)](#reproducing-the-results)

Sheikh Abdul Wahab · Ayesha Saadia (corresponding) · Noshina Tariq
Air University and National University of Computer and Emerging Sciences, Islamabad, Pakistan

*Manuscript under revision at* **Discover Computing** *(Revision Round 3)*

</div>

---

## Contents

- [Overview](#overview)
- [Key results](#key-results)
- [What the framework covers](#what-the-framework-covers)
- [Architecture](#architecture)
- [Method](#method)
- [Experimental configuration](#experimental-configuration)
- [Reproducing the results](#reproducing-the-results)
- [Repository structure](#repository-structure)
- [Manuscript to artefact map](#manuscript-to-artefact-map)
- [Reviewer evidence index](#reviewer-evidence-index)
- [Detailed findings](#detailed-findings)
- [Scope and limitations](#scope-and-limitations)
- [Environment](#environment)
- [Data availability](#data-availability)
- [Citation](#citation)
- [Contact](#contact)

---

## Overview

Centralized intrusion detection for IoT forwards raw traffic to one location, which exposes data, consumes bandwidth and scales poorly. **FedGraph-IDS** keeps traffic records on the clients and learns a shared detector through federated optimization:

- each traffic record is a node of a **directed feature-similarity k-nearest-neighbour graph** (k = 10);
- each client trains a **GraphSAGE-based classifier** with node attention on the **induced subgraph of its own records**;
- local training uses the **FedProx** proximal objective (μ = 0.01), and client models are combined by **sample-count-weighted aggregation**, either flat or through an optional **client → fog → cloud** hierarchy.

This repository contains the executable notebook, configuration, partition indices, per-round logs, result tables and figures that produce **every number reported in the revised manuscript**. No result value is typed in by hand; the notebook computes all of them when it runs.

---

## Key results

Held-out CIC-IoT-2023 test split, n = 30,000 (15,000 benign / 15,000 attack). Primary configuration: 400 non-IID clients, Dirichlet α = 0.5, 20 rounds, 30 local steps, FedProx μ = 0.01, seed 42.

| Protocol | Accuracy | Precision | Recall | F1-score | FPR | MCC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Transductive** (shared graph) | **98.81%** | 99.88% | 97.73% | **98.80%** | 0.11% | 0.9764 |
| **Fully inductive** (test records unseen during graph construction and training) | **98.84%** | 99.95% | 97.72% | **98.82%** | 0.05% | 0.9770 |

- 95% Wilson interval for transductive accuracy: **98.68–98.93%**; ROC-AUC 0.9965, PR-AUC 0.9975.
- The inductive pipeline matches the transductive one, so the result **does not depend on transductive information**.
- Federated training matches the centralized classifier (**98.80% vs 98.83% F1**) while raw traffic stays on the clients.

| Property (simulation) | Result |
|---|---|
| Partial participation (10 / 25 / 50% of 400 clients) | payload 256–1,280 MiB vs 2,560 MiB per round; F1 stays at 98.79–98.80% |
| Heterogeneous client resources (5 / 10 / 20 / 30 local steps) | round time 82 s vs 156 s; F1 98.78% |
| Client → fog → cloud aggregation (20 fog nodes, 400 clients) | cloud-bound traffic 2,560 → 128 MiB per round (**−95%**); identical model to flat aggregation |
| Constrained-device proxy (1 CPU thread) | 9.7 ms to score a 350-record client subgraph; 2.1 s per local round |
| Unseen attack family (Mirai withheld from training) | **99.9%** detected |
| 20% label-flipping clients | F1 99.13% → 98.95% with weighted averaging |

---

## What the framework covers

Each property is backed by a dedicated experiment, and the claims are worded according to the measured result.

| Property | Evidence | Scope of the claim |
|---|---|---|
| **Scalability** | 400 clients, partial participation, heterogeneous resources, runtime, memory, update size, bandwidth sensitivity | single-process simulation; deployment latency and energy not measured |
| **Privacy-preserving FL** | raw records never leave clients; update clipping + Gaussian noise with Rényi-DP accounting; explicit threat model | privacy-aware, **not** differentially private (ε is too large to be meaningful) |
| **Resource constraints** | 3.20 MiB update (float32), 198 MiB peak GPU memory per client update, CPU-only scoring and training times | measured on a CPU thread used as a gateway proxy |
| **Adversarial resilience** | 20% label-flipping clients; weighted mean vs coordinate-wise median aggregation | limited probe; poisoning, backdoor and gradient-inversion attacks not evaluated |
| **Adaptability to new attacks** | leave-one-family-out training; per-family detection | generalizes to unseen floods; rare stealthy families are missed |
| **Fog computing** | implemented two-level client → fog → cloud aggregation (Eq. 2a) | verified to reproduce flat aggregation exactly |

---

## Architecture

<p align="center">
  <img src="docs/figures/Fig1_workflow.png" width="95%" alt="Research workflow"><br>
  <em>Fig. 1. Research workflow: preprocessing, graph construction, federated client training, aggregation and evaluation.</em>
</p>

<p align="center">
  <img src="docs/figures/Fig2_architecture.png" width="95%" alt="IoT, fog and cloud layers"><br>
  <em>Fig. 2. IoT, fog and cloud layers. The fog tier performs optional fog-level aggregation.</em>
</p>

<p align="center">
  <img src="docs/figures/Fig3_sequence.png" width="95%" alt="Sequence of one federated round"><br>
  <em>Fig. 3. One federated training round between the IoT device (client), fog node and cloud server; repeated for R = 20 rounds.</em>
</p>

---

## Method

### Data and preprocessing
- **Dataset:** a class-balanced sample of **200,000 CIC-IoT-2023 records** (100,000 BenignTraffic, 100,000 attack), drawn deterministically from the first 18 files of the public CSV release (`part-00000` to `part-00017`).
- **Split:** stratified 70/15/15 → **140,000 / 30,000 / 30,000**, seed 42.
- **Labels:** `BenignTraffic` → 0, all attack classes → 1.
- **Features:** all **46** numeric flow features. ±∞ are mapped to missing; median imputation and standardization are **fitted on the training split only** and applied unchanged to validation and test records.
- Pearson correlation (|ρ| > 0.9, training split) flags 9 of the 46 features as redundant. Filtering them is evaluated as an ablation; the primary classifier uses all 46.
- **BoT-IoT is not used** in any experiment.

### Graph construction
Each node is one traffic record. Edges are the 10 nearest neighbours in standardized feature space:

$$D(i,j)=\lVert x_i-x_j\rVert_2,\qquad E=\{(i,j)\mid j\in N_{10}(i)\}$$

- **Transductive protocol:** one shared graph over all splits. Each client trains only on the induced subgraph of its own training records, so held-out features never enter local training.
- **Inductive protocol:** the graph is built from the 140,000 training records only. Each unseen record is attached to its ten nearest training records through incoming edges, so held-out records influence neither training nor each other (Eq. 7a). Scoring in batches of 1,000 or all at once gives identical predictions.
- The graph is strongly label-homophilous: **98.9%** of edges connect records of the same class, compared with 50% for a random graph.

### Model
Two GraphSAGE layers (mean aggregation, root weight, LayerNorm), node-level attention over the second-layer embeddings, a 2-layer BiLSTM branch (sequence length one, so it acts as a gated non-linear transformation), residual fusion and a binary classifier. Hidden size 128, embedding size 64, dropout 0.30; 838,916 parameters.

### Federated optimization
Client $k$ minimizes the FedProx objective:

$$L_k^{\mathrm{FedProx}}(\theta)=L_k(\theta)+\frac{\mu}{2}\lVert\theta-\theta_t\rVert_2^2,\qquad \mu=0.01$$

The server performs the same sample-count-weighted averaging for FedAvg and FedProx:

$$\theta^{t+1}=\sum_{k\in S_t}\frac{n_k}{n}\,\theta_k^{t+1}$$

With $F$ fog nodes, each fog node averages its clients $C_f$ and the cloud averages the fog models (Eq. 2a). Under full participation this equals the flat average, while only $F$ models instead of $K$ cross the wide-area link:

$$\theta_f^{t+1}=\sum_{k\in C_f}\frac{n_k}{N_f}\,\theta_k^{t+1},\qquad \theta^{t+1}=\sum_{f=1}^{F}\frac{N_f}{n}\,\theta_f^{t+1}$$

---

## Experimental configuration

| Group | Setting | Value |
|---|---|---|
| Data | Records / split | 200,000 / 140,000 – 30,000 – 30,000 (stratified, 1:1 class ratio) |
| Graph | Neighbours | directed kNN, k = 10 (Euclidean, standardized features) |
| Model | Hidden / embedding / dropout | 128 / 64 / 0.30 |
| Federated | Clients / partition | 400, class-wise Dirichlet α = 0.5 over training records only |
| Federated | Rounds / local work | 20 rounds; 30 full-batch optimizer steps per client per round |
| Optimizer | AdamW | lr 10⁻³, weight decay 10⁻⁵, β = (0.9, 0.999), ε = 10⁻⁸; state reset each round |
| Objective | Local loss | class-weighted cross-entropy + FedProx term (μ = 0.01) |
| Stability | Gradient clipping | global ℓ2 norm 5.0 (all runs) |
| Primary run | Update clipping / noise | not used (evaluated only in the separate privacy study) |
| Controlled studies | Clients | 50 (ablation, non-IID sweep, privacy, adversarial probe, fog check) |
| Non-IID sweep | Partitions | IID, α ∈ {1.0, 0.5, 0.1}, each with FedAvg and FedProx |
| Scalability | Participation / resource tiers | {10, 25, 50, 100}% / {5, 10, 20, 30} local steps |
| Fog | Fog nodes | 5 (50 clients), 20 (400 clients) |
| Privacy | Noise σ / update clip / δ | {0.005, 0.01, 0.02} / 1.0 / 10⁻⁵ |
| Adversarial | Malicious fraction | 20% label-flipping clients |
| Evaluation | Metrics | accuracy, precision, recall, F1, FPR, balanced accuracy, MCC, ROC-AUC, PR-AUC, 95% Wilson intervals |
| Reproducibility | Seed | 42 |

The complete configuration is written by the notebook to `config_and_environment.json`.

---

## Reproducing the results

1. Open `FedGraphIDS_Revision.ipynb` in **Google Colab** and select **Runtime → Change runtime type → GPU** (a T4 is sufficient).
2. Choose **Runtime → Run all**.
3. **Data:** if `MyDrive/CICIoT2023/` exists, it is used. Otherwise the CIC-IoT-2023 CSV release (169 files) is downloaded from Kaggle (`madhavmalhotra/unb-cic-iot-dataset`), and Kaggle credentials may be requested.
4. Every experiment stores its outputs in `MyDrive/FedGraphIDS_Revision/runs/<tag>/`. If the notebook is re-run, completed experiments are reloaded instead of retrained, so an interrupted session can simply be resumed.
5. The notebook rebuilds the identical 200,000-record sample and verifies it against the label counts of the original run (`R1_sample_fingerprint.csv`). It also compares the primary result with the manuscript values (`Check_primary_vs_manuscript.csv`).

> The F1-score of the primary run reads 98.80% (98.79% in the original CPU run) because of floating-point differences between CPU and GPU execution; all other primary metrics are reproduced exactly.

---

## Repository structure

```text
.
├── FedGraphIDS_Revision.ipynb          # executable notebook: data → graph → models → FL engine → all experiments
├── README.md
├── config_and_environment.json         # experiment configuration, software versions, hardware
├── FedGraphIDS_revision_tables.xlsx    # every result table in one workbook (one sheet per table)
├── ALL_RUNS_summary.csv                # one row per experiment: protocol, setting and all metrics
├── tables/                             # the same tables as individual CSV files
├── figures/                            # figures generated by the notebook
├── runs/<tag>/                         # per-experiment outputs: history.csv, client_log.csv, final.json,
│                                       # test_predictions.npz, model.pt, partition indices
└── docs/figures/                       # architecture figures used in this README (Figs. 1–3)
```

---

## Manuscript to artefact map

| Manuscript item | Content | Artefact | Notebook |
|---|---|---|---|
| Table 1 | Dataset composition per split and attack family | `Table1_revised_dataset_composition.csv` | §1 |
| Table 2 | Executed configuration and environment | `Table2_revised_configuration.csv`, `config_and_environment.json` | §0.2, §12 |
| Table 3 | Primary test performance, transductive and inductive | `Table3_revised_primary.csv`, `Table3_wilson_intervals.csv`, `Table_R2_transductive_vs_inductive.csv` | §5, §7 |
| Table 4 | Non-IID robustness and client-level dispersion | `Table_R4_noniid_robustness.csv`, `client_dispersion.csv` | §9.1 |
| Table 5 | Detection of withheld attack families | `Table_zero_day_unseen_family.csv`, `Table_family_detection.csv` | §9.2 |
| Table 6 | Controlled ablation and matched federated baselines | `Table4_revised_ablation.csv` | §8 |
| Table 7 | Overall comparison (centralized, federated, inductive) | `Table5_revised_overall.csv` | §5, §6, §7 |
| Table 8 | Literature comparison | reported values from the cited studies | — |
| Table 9 | Runtime, memory, payload, fog, bandwidth, CPU footprint | `Table7_revised_scalability.csv`, `Table_R5_fog_aggregation.csv`, `Table_R5_bandwidth_sensitivity.csv`, `Table_R5_edge_cpu_footprint.csv` | §10 |
| Table 10 | Proposed vs evaluated safeguards, privacy, label flipping | `Table_R6_proposed_vs_evaluated_safeguards.csv`, `Table_R6_privacy_sensitivity.csv`, `Table_R6_label_flipping_probe.csv` | §11 |
| Fig. 6 | Correlation before and after filtering | `Fig5_6_correlation_before_after.png` | §1 |
| Fig. 7 | Client data distribution (400 clients) | `Fig7_client_distribution_400.png` | §5 |
| Figs. 8–9 | Confusion matrices, transductive and inductive | `Fig8_9_confusion_primary.png`, `R2_confusion_inductive.png` | §5, §7 |
| Fig. 10 | Convergence of the primary run | `Fig10_11_convergence_primary.png` | §5 |
| Fig. 11 | FedAvg vs FedProx at 400 clients | `R3_fedavg_vs_fedprox_400.png` | §8.1 |
| Fig. 13 | Convergence under heterogeneity | `R4_convergence_by_heterogeneity.png` | §9.1 |
| Figs. 12, 14–18 | Non-IID, unseen families, ablation, scalability, privacy and adversarial panels | plotted directly from the tables in `FedGraphIDS_revision_tables.xlsx` | §8–§11 |

Additional audit outputs: `R1_sampler_file_log.csv` (files read), `R2_edge_audit_transductive.csv` / `R2_edge_audit_inductive.csv` (edge origin audit), `R2_inductive_batch_invariance.csv`, `R2_R8_preprocessing_report.csv`, `R3_correlation_filter_removed_features.csv`, `R7_graph_statistics.csv`, `R8_feature_list.csv`, `R8_parameter_counts.csv`.

---

## Reviewer evidence index

Each notebook section opens with the review comment it answers, and each code cell is labelled **"Reviewer evidence"**.

| Comment | Requested | Notebook section |
|---|---|---|
| Editor | Consistent dataset and protocol descriptions | §1 |
| Editor | Information leakage of transductive graph construction | §1.4, §2, §7 |
| Editor | Contribution of individual components | §8 |
| Editor | Qualified privacy, scalability and non-IID claims | §9, §10, §11 |
| Editor | Presentation and mathematical consistency | §12, §13 |
| Major 1 | Exact dataset composition, splits and experiment per result | §1.1–§1.5 |
| Major 2 | Train-only preprocessing, test-feature exposure, inductive evaluation | §1.4, §2, §4.2, §7, §9.2 |
| Major 3 | Ablation of each component; FedAvg vs FedProx | §8.1, §8.2 |
| Major 4 | IID, α = 1.0 / 0.5 / 0.1; dispersion, F1, FPR, convergence | §9.1 |
| Major 5 | Time, memory, update size, bandwidth, participation, heterogeneous resources | §10.1–§10.3 |
| Major 6 | Perturbation statements, formal accounting, threat model, safeguards | §11.1–§11.2 |
| Major 7 | Graph semantics; comparison with a non-graph baseline | §2.1, §6.1, §8.2 |
| Major 8 | Equations, hyperparameters, procedures, released code | §0.2, §12 |

---

## Detailed findings

<details>
<summary><b>Controlled ablation (50 clients, α = 0.5, 20 rounds, 30 local steps)</b></summary>

| Variant | F1-score | FPR |
|---|:---:|:---:|
| Full FedGraph-IDS (FedProx) | 99.13% | 0.06% |
| Full model, FedAvg (μ = 0) | 99.08% | 0.01% |
| Non-graph twin (GraphSAGE → linear layers) | 99.25% | 0.06% |
| Without node attention | 99.13% | 0.14% |
| BiLSTM replaced by linear projection | 99.12% | 0.11% |
| Without local gradient clipping | 99.13% | 0.06% |
| With correlation filtering | 99.06% | 0.07% |
| Federated GraphSAGE baseline | 99.12% | 0.15% |
| Federated GAT baseline | 99.05% | 0.18% |

Each component changes F1 by less than 0.15 percentage points; attention and the BiLSTM mainly lower the false-positive rate. All values are in `Table4_revised_ablation.csv`.
</details>

<details>
<summary><b>Non-IID robustness</b></summary>

- Test F1 stays between **98.96% and 99.13%** for IID and Dirichlet α ∈ {1.0, 0.5, 0.1}.
- FedProx is slightly better than FedAvg for IID, α = 1.0 and α = 0.5 (+0.05 to +0.14 points) and slightly worse for α = 0.1 (−0.12 points, FPR 0.61%).
- Client-level dispersion grows with heterogeneity (std. of client accuracy 0.16 points for IID vs 0.69–0.77 points for α = 0.1).
- Both algorithms come within one point of their best validation F1 in one to three rounds. FedProx therefore performs comparably to FedAvg rather than consistently improving robustness.
</details>

<details>
<summary><b>Detection of previously unseen attack families</b></summary>

| Withheld family | Detected when never seen |
|---|:---:|
| Mirai | 99.9% |
| Reconnaissance | 15.0% |
| Spoofing | 0.5% |

Unseen floods are detected because they resemble the DDoS and DoS traffic seen in training; rare, low-volume families (about 2% of attack records) remain hard to detect even when present in training.
</details>

<details>
<summary><b>Privacy accounting and adversarial probe</b></summary>

- With update clipping (ℓ2 = 1.0) and Gaussian noise σ ∈ {0.005, 0.01, 0.02}, test F1 stays at 99.11% (reference 99.13%).
- Rényi-DP accounting over 20 rounds gives ε ≈ 440,115 / 110,115 / 27,615 (δ = 10⁻⁵). These values give **no meaningful differential-privacy guarantee**, so the mechanism is reported as heuristic update perturbation.
- **Threat model:** clients are honest, and the single aggregator is honest-but-curious; it sees individual client models because secure aggregation is not implemented.
- 20% label-flipping clients: F1 99.13% → 98.95% with weighted averaging and 98.86% with coordinate-wise median aggregation, which brings no additional benefit.
</details>

<details>
<summary><b>Scalability and resources</b></summary>

- Update size 3.20 MiB (float32); about 54 s per client and round at 1 Mbps, 5.4 s at 10 Mbps.
- Peak incremental GPU memory per client update: 198 MiB; process-memory increase on CPU: 69 MiB.
- Full participation with 400 clients: 156 s per round and 2,560 MiB payload. Sampling 10–50% of the clients: 16–74 s and 256–1,280 MiB, with F1 at 98.79–98.80%.
</details>

---

## Scope and limitations

- **Single dataset:** a single 200,000-record CIC-IoT-2023 sample with binary labels and a single seed (42). Repeated seeds and cross-dataset evaluation are future work.
- **Simulation only:** clients are executed sequentially on one machine. Network traffic is estimated analytically, and deployment latency, energy and wireless effects were not measured.
- **No differential privacy:** the framework is privacy-aware (raw data stay local), not differentially private. Secure aggregation is not implemented.
- **Limited adversarial evaluation:** only label flipping was probed. Model poisoning, backdoor and gradient-inversion attacks were not evaluated.
- **Graph semantics:** the graph encodes feature-space similarity between traffic records, not physical communication between devices. A non-graph twin performs comparably, so the graph's value lies in neighbourhood-based scoring of new records, not in extra accuracy.

---

## Environment

| Component | Version |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.14.1 (CUDA 13.0) |
| PyTorch Geometric | 2.8.1 |
| NumPy / pandas / scikit-learn | 2.4.6 / 2.2.3 / 1.6.1 |
| Hardware | Google Colab, NVIDIA Tesla T4, 2 vCPUs, 12.7 GB RAM |
| Federated framework | custom single-process PyTorch simulation (no external FL framework) |

---

## Data availability

CIC-IoT-2023 is publicly available from the Canadian Institute for Cybersecurity: <https://www.unb.ca/cic/datasets/iotdataset-2023.html>. Use of the dataset is subject to the provider's terms. The sample definition, split indices, client-partition indices and generated result tables are provided in this repository.

---

## Citation

If you use this code or the results, please cite:

```bibtex
@article{wahab2026fedgraphids,
  title   = {Scalable and Privacy Aware Intrusion Detection for IoT Networks Using Federated Graph Learning},
  author  = {Wahab, Sheikh Abdul and Saadia, Ayesha and Tariq, Noshina},
  journal = {Discover Computing},
  year    = {2026},
  note    = {Under revision}
}
```

---

## Contact

- **Ayesha Saadia** (corresponding author), Faculty of Computing and Artificial Intelligence, Air University, Islamabad: ayeshasaadia23@gmail.com
- **Sheikh Abdul Wahab**, Department of Avionics Engineering, Air University, Islamabad: 232886@students.au.edu.pk
- **Noshina Tariq**, Department of Artificial Intelligence and Data Science, National University of Computer and Emerging Sciences, Islamabad: noshinatariq23@yahoo.com
