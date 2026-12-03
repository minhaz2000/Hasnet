# HSANet

Brain tumor MRI classification (4 classes) using EfficientNet-B3, depthwise-separable multi-scale attention (AMSM), and an evidential classifier.

**Team:** Tareque Jamil Josh, Md. Minhazur Rahman Mim, Md. Aminur Rahman Joy, Md. Assaduzzaman, Sheak Rashed Haider Noori  
**Dept. of CSE, Daffodil International University, Dhaka**  
Contact: assaduzzaman.cse@diu.edu.bd

## Results (BRISC 2025 test)

| Metric | HSANet v6 |
|--------|-----------|
| Accuracy | 99.2% |
| Macro-F1 | 99.30% |
| Params | 10.97M |
| PMRAM-BD (external) | 97.41% |

Metrics: `hsanet_results v6/results/` · Figures: `hsanet_results v6/figures/`

## Setup

```bash
pip install -r requirements.txt
```

Run `hsanet-v6.ipynb` (main). `hsanet-v5.ipynb` is an older build with an extra DAM attention block (removed in v6).

**Datasets**

- [BRISC 2025](https://www.kaggle.com/datasets/briscdataset/brisc2025) — train/test  
- [PMRAM-BD](https://data.mendeley.com/datasets/m7w55sw88b/1) — external test  

Set `DATASET_PATHS` in the notebook for local paths, or attach datasets on Kaggle.

## Revision Experiments

Added during peer review (see `revision_experiments/`):

| Experiment | Script | Output | What it tests |
|-----------|--------|--------|---------------|
| 1 — Quick Analysis | `exp_01_quick_analysis.py` | `results/` (6 JSONs, 2 plots) | FLOPs/memory profiling, bootstrap CIs, Holm-Bonferroni, selective prediction, uncertainty comparison, AMSM params |
| 2 — EDL Baselines | `exp_02_edl_baselines.py` | `results/edl_baselines_results.json` | Trains EDL heads on ViT, DenseNet-121, EfficientNet-B3, Swin-Tiny |
| 3 — Multi-seed | `exp_03_multiseed.py` | `results/multiseed_results.json` | 3-seed runs of HSANet, ViT-B and DenseNet-121 (mean ± std) |

All experiments share network definitions and data loading via `hsanet_common.py`.

**Setup:** Requires pretrained model checkpoints from `hsanet_results v6/models/` and the BRISC 2025 + PMRAM-BD datasets in `Datasets/`. Run from `revision_experiments/`:

```bash
cd revision_experiments
python exp_01_quick_analysis.py   # no training required, reads existing checkpoints
python exp_02_edl_baselines.py    # trains EDL baselines from scratch (~2–3 h)
python exp_03_multiseed.py        # multi-seed training (~4 h)
```

Output JSONs in `revision_experiments/results/` correspond to all tables and figures cited in the revision response letter.

## Layout

```
hsanet-v6.ipynb
hsanet-v5.ipynb
requirements.txt
hsanet_results v6/
  results/*.json
  figures/*.png
revision_experiments/
  exp_01_quick_analysis.py
  exp_02_edl_baselines.py
  exp_03_multiseed.py
  hsanet_common.py
  results/
    amsm_params.json
    bootstrap_cis.json
    edl_baselines_results.json
    flops_memory_profiling.json
    holm_bonferroni.json
    multiseed_results.json
    selective_prediction.json
    selective_prediction_curves.png
    uncertainty_comparison.json
    uncertainty_comparison_hist.png
```

Trained `.pth` checkpoints are not in the repo (size).

## Citation

BRISC dataset: Fateh et al., *Scientific Data*, https://doi.org/10.1038/s41597-026-06753-y

## License

MIT — see `LICENSE`.
