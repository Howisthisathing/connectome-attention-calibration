# How Much Does Attention Add Beyond Graph Centrality?

Code and results for:

> S. Dumbre Patil and U. M. Chaskar, "How Much Does Attention Add Beyond Graph Centrality? Evidence from Structural Connectome Transformers," CMES 2027.

We train small transformer encoders on HCP structural connectomes (962 subjects, 73 regions) using masked edge reconstruction. We then test whether their attention tells us anything beyond classical graph measures (degree, strength, betweenness, clustering, participation). The tests include:
- untrained controls;
- an anatomical-identity ablation;
- leakage-free held-out edge prediction;
- layer- and head-wise analysis;
- seed-to-seed stability;
- a comparison with gradient-based attribution.

## Repository layout

```
code/
  model.py                 transformer encoder, edge masking, masked loss
  train_colab.ipynb        training and attention extraction (Colab, T4 GPU)
  analysis.py              main analysis: coupling, CVs, depth, robustness  -> results/results.json
  revision_analysis.py     controls and statistics, layers/heads, saliency-map similarity,
                           leakage-free edge prediction, gradient attribution -> results/revision_results.json
  fa_length_analysis.py    pre-QC statistics and FA / fibre-length check     -> results/fa_length_results.json
  make_figures.py          paper figures 1-3 -> figures/
  make_brainmap_figure.py  paper Fig. 4 (strength and attention maps, seeds 0-2)
                           -> figures/fig4_brainmaps.*, results/brainmap_stats.json
  requirements.txt
data/
  splits.npz               train/val/test subject indices (seed 42)
  test_idx.npy             test indices
  history_*.npy            training and validation loss per epoch (10 seeds x 2 models)
  model_*.pt               trained weights (seeds 0, 3, 4) and untrained controls
  history_depth{4,6}_seed{3-9}.npy, model_depth{4,6}_seed{3-9}.pt
                           depth sweep (Table IV): loss histories and weights for seeds 3-9
results/                   all numbers reported in the paper
figures/                   figures used in the paper
```

Figure files and the paper:

| Paper | File |
|---|---|
| Fig. 1 (Louvain resolution sweep and partition) | `figures/figA_community.*` |
| Fig. 2 (layer- and head-wise association) | `figures/figC_layers.*` |
| Fig. 3 (seed stability) | `figures/figB_stability.*` |
| Fig. 4 (strength and attention maps) | `figures/fig4_brainmaps.*` |

`make_figures.py` also writes some exploratory figures (`fig1`–`fig7`) that are not in the paper.

Depth sweep (Table IV): ten seeds per depth. The 2-layer row is the main profile-only model (`attn_A*`, `history_A*`). For 4 and 6 layers, seeds 0–2 come from the depth cell of the notebook, and their best validation losses are written into `analysis.py` because their loss histories were not saved. Seeds 3–9 were trained with the same settings, and their histories and weights are in `data/`.

Naming: `A` is the profile-only model ($M_P$) and `B` is the identity-embedding model ($M_{P+I}$). A file with no seed suffix is seed 0.

## Where each number in the paper comes from

`R` is `results/results.json`, `RV` is `results/revision_results.json`, `FA` is `results/fa_length_results.json` and `BM` is `results/brainmap_stats.json`.

| Paper | Result file and key |
|---|---|
| Sec. III-A, QC and cohort | `R: qc` (pre-QC counts: `FA: pre_qc`) |
| Sec. III-B, Fig. 1, Louvain sweep and AMI | `R: louvain_sweep`, `R: partition`, `R: partition_AMI` |
| Table I, best validation loss | `R: best_val_loss_A`, `R: best_val_loss_B` (parameter counts from `code/model.py`) |
| Table II, trained vs. untrained, ten controls, tests and CIs | `RV: table3_10ctrl` |
| Sec. IV-C, Fig. 2, layers and heads | `RV: layer_head` |
| Table III, leakage-free edge prediction | `RV: edge_prediction.leakage_free` (leaky row: `RV: edge_prediction.leaky`; design: `RV: edge_prediction.design`) |
| Sec. IV-E, Fig. 3, CVs with CIs and MAD | `RV: cv_bootstrap`; degree range and ~41× ratio: `R: degree_range_profile`, `R: attn_to_loss_cv_ratio` |
| Sec. IV-E, saliency-map agreement | `RV: saliency_similarity` |
| Fig. 4, map correlations | `BM` |
| Table IV, depth | `R: depth` |
| Sec. IV-G, gradient attribution | `RV: gradient` |
| Sec. IV-H, own vs. cohort-mean degree | `R: own_vs_cohort` |
| Sec. IV-H, minimum-degree restriction (ten seeds) | `RV: min_degree_10seeds` |
| Sec. IV-H, FA and fibre length | `FA: edge_partial` |

Notes:
- **Table numbering.** The key `table3_10ctrl` is named after an earlier draft's numbering. It is Table II in the final paper.
- **Untrained controls.** `R: table3` and `R: per_seed["untrained_*"]` still hold the older values from **five** untrained controls (seeds 0–4). The paper uses ten controls, from `RV: table3_10ctrl` and `RV: per_seed_untrained10`. Trained values are the same in both files.
- **Superseded keys.** `R: min_degree` (seed 0 only) and `R: auc_reconstructed` (an earlier edge-prediction protocol) are not used in the final paper. Use `RV: min_degree_10seeds` and `RV: edge_prediction` instead.

## Data

The connectomes are **not redistributed** here. To get them:

1. Go to [braingraph.org](https://braingraph.org) → *Download PIT group connectomes* and download the **1064 robust HCP connectomes, 83-node (scale 33) resolution**, as GraphML (Varga & Grolmusz, 2021).
2. Unzip into `data/graphml/`.

Use of the data is subject to the [WU-Minn HCP Open Access Data Use Terms](https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).

The processed connectome file (`scale33_normalized.npz`) and the attention tensors (`attn_*.npy`, about 1.4 GB) are too large for GitHub or are derived from HCP data. They are produced by the notebook.

## Reproducing the results

```bash
pip install -r code/requirements.txt

# 1. train models and extract attention (GPU; about 5 h on a T4)
#    open code/train_colab.ipynb in Colab and set D to your data folder

# 2. analyses (CPU)
python code/analysis.py            # about 3 min
python code/revision_analysis.py   # about 20 min
python code/fa_length_analysis.py  # needs data/graphml/

# 3. figures
python code/make_figures.py
python code/make_brainmap_figure.py
```

## Citation

```bibtex
@inproceedings{dumbrepatil2027attention,
  title     = {How Much Does Attention Add Beyond Graph Centrality? Evidence from
               Structural Connectome Transformers},
  author    = {Dumbre Patil, Sharanya and Chaskar, U. M.},
  booktitle = {CMES 2027},
  year      = {2027}
}
```

## Licence

MIT. See `LICENSE`.
