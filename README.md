# Q-SEA: Query-Conditioned Selective English Alignment for Cross-Lingual Retrieval

A clean, modular, strictly reproducible PyTorch + FAISS research repository implementing **Q-SEA (Query-Conditioned Selective English Alignment)**.

## Overview

Q-SEA aligns frozen non-English query representations $e_i \in \mathbb{R}^D$ toward an English retrieval space without updating the frozen retriever or English passage index:

1. **Stage A — Offline Alignment Space (`src/qsea/stage_a/alignment_space.py`)**
   - Fit **strictly on the `train` split** per `(backbone, lang)`.
   - Computes pairwise shifts $\Delta_i = z_i - e_i$, mean shift $v_L = \frac{1}{N}\sum_i \Delta_i$, centered residuals $\epsilon_i = \Delta_i - v_L$, and top-$r$ right singular vectors $U_r \in \mathbb{R}^{D \times r}$ ($U_r^\top U_r = I_r$).
   - Supports direct-SVD ablation (`use_mean_shift=False`, $v_L = \mathbf{0}$).
2. **Stage B — Offline Relevance Oracle (`src/qsea/stage_b/oracle.py`)**
   - Computes unnormalized positive/negative centroids $p_i, n_i$ and margin direction $b_i = p_i - n_i$.
   - Computes linear margin gains $G_{it} = a_{it}^*(u_t^\top b_i)$ and binary mask $m_{it}^* = \mathbb{1}[G_{it} > 0]$ (plus optional `max_k`, `cosine_greedy`, and `alignment_only` oracles).
3. **Feasibility Check (`scripts/05_feasibility_check.py`)**
   - Evaluates held-out `dev` oracle upper bounds (frozen, mean shift, EN reference, low-rank, linear selective, cosine-greedy, alignment-only) and residual predictability ($R^2$, coefficient sign accuracy).
4. **Stage C — Query-Conditioned Module $T_\Theta(e_i, L)$ (`src/qsea/models/qsea.py`)**
   - Frozen buffers $v_L, U_r$; shared MLP $D \to h$ (`GELU`); three heads ($a_i, m_i, \gamma_i$); single-gate, two-gate, no-gate, and inference `gate_threshold` variants.
   - Exact parameter count for $(D=1024, h=256, r=32)$: **279,105** trainable parameters.
   - Two-phase training (Warm-up on $\mathcal{L}_{\text{coef}} + \mathcal{L}_{\text{sel}}$, then Joint training with multi-positive InfoNCE + $\mathcal{L}_{\text{EN}} + \mathcal{L}_{\text{coef}} + \mathcal{L}_{\text{sel}} + \mathcal{L}_{\text{reg}} + \mathcal{L}_{\text{margin}}$).
5. **Baselines & Statistical Evaluation (`src/qsea/models/baselines.py`, `src/qsea/evaluation/`)**
   - Unified `BaseQueryAligner` interface across Frozen, GlobalShift, Procrustes/Ridge Affine, parameter-matched DirectResidualMLP, LowRankMapper, RandomSelectorQSEA, LearningToSelectAdapter, RawCoordinateQSEA, and TranslateToENEval.
   - nDCG@10, MRR@10, Recall@100, XOR-Retrieve R@2kt/R@5kt, HarmRate, RecoveryRate, latency `p50`/`p95`, paired bootstrap (`n_resamples=10000`), and Holm-Bonferroni correction.

## Installation

```bash
pip install -e ".[dev]"
```

## Quick Verification

Run the full unit and end-to-end test suite:

```bash
pytest -v
```

Run the synthetic end-to-end smoke test (Stages A -> B -> Feasibility -> C -> Baselines -> Evaluation) in < 30 seconds on CPU:

```bash
python scripts/run_smoke_test.py --config configs/smoke_test.yaml
```

## Full Stage-by-Stage Pipeline Commands

```bash
# 1. Prepare leak-free train/dev/test splits by original query ID
python scripts/01_prepare_data.py --config configs/mmarco_e5.yaml

# 2. Encode corpus/queries in FP16 memmap & mine leak-free hard negatives
python scripts/02_encode_and_mine.py --config configs/mmarco_e5.yaml

# 3. Fit Stage A alignment space (train split only)
python scripts/03_fit_stage_a.py --config configs/mmarco_e5.yaml

# 4. Build Stage B offline relevance oracle targets
python scripts/04_build_stage_b_oracle.py --config configs/mmarco_e5.yaml

# 5. Run held-out dev feasibility check & predictability diagnostics
python scripts/05_feasibility_check.py --config configs/mmarco_e5.yaml

# 6. Train Q-SEA (multi-seed, two-phase warm-up + joint)
python scripts/06_train_qsea.py --config configs/mmarco_e5.yaml

# 7. Train all baseline aligners under identical backbone & index
python scripts/07_train_baselines.py --config configs/mmarco_e5.yaml

# 8. Evaluate, compute HarmRate/RecoveryRate, paired bootstrap CIs & Holm-Bonferroni
python scripts/08_evaluate_and_test.py --config configs/mmarco_e5.yaml
```

For BGE-M3, replace `configs/mmarco_e5.yaml` with `configs/mmarco_bgem3.yaml`. For out-of-domain XOR-Retrieve evaluation (no parallel English queries needed), use `configs/xor_eval.yaml`.
