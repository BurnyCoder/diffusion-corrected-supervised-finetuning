# Methodology & Reproducibility Guide

## 1. Scientific Method & Pre-Registered Protocol
Every hypothesis (**H1–H5**), primary metric, statistical test, and explicit falsification criterion was frozen in [reports/preregistration.md](../reports/preregistration.md) (and refined pre-results in Addendum 1.1 after [Adversarial Review #1](../reports/reviews/review-01-preregistration.md)) before running a single model forward pass.

## 2. Exact Mathematical Correspondence to Upstream Work
1. **Information Projection Target ([arXiv:2610.02140](https://arxiv.org/abs/2610.02140)):**
   $$p_{\mathcal{C}}(y \mid x) = \arg\min_{\pi \in \mathcal{P}_{\mathcal{C}}} \mathrm{KL}(\pi \| p_{\text{base}}) \propto p_{\text{base}}(y \mid x)\,\mathbf{1}(y \in \mathcal{C}).$$
2. **Conditional MDLM NELBO Objective ([arXiv:2406.07524](https://arxiv.org/abs/2406.07524), [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)):**
   $$\mathcal{L}_{\text{MDLM}}(\phi) = \mathbb{E}_{(x,y)\sim\mathcal{D}_{\text{base}},\, t \sim \mathcal{U}(\epsilon, 1),\, y_t \sim q_t(\cdot\mid y)}\left[\frac{1}{t}\sum_{i: y_{t,i}=\text{[MASK]}} -\log D_\phi(y_i \mid x, y_t)\right]$$
   using `right_shift_logits=True` (Dream/DiffuLLaMA 1-token AR shift) and antithetic stratified timesteps (`kuleshov-group/mdlm/diffusion.py:995`).
3. **ReMDM Backward Remasking Kernel ([arXiv:2503.00307](https://arxiv.org/abs/2503.00307)):**
   Unmasked response tokens transition back to `[MASK]` with confidence-weighted rate $\sigma_{t,i} \le \sigma_{\max}(t,s) = \min(1, \frac{1-\alpha_s}{\alpha_t})$, while masked tokens unmask according to $D_\phi(y_0 \mid x, y_t)$ with mass $\frac{\alpha_s - (1-\sigma_t)\alpha_t}{1-\alpha_t}$. Prompt tokens remain pinned with $\sigma_{t,i} = 0$.

## 3. Data Integrity & Decontamination
Automated testing (`tests/test_contamination.py`) discovered **7 exact duplicate molecule questions** between upstream `sci_data/train_data.jsonl` and `sci_data/test_data.jsonl` (same SMILES & property question, differing only in shuffled MCQ distractors). Our pipeline:
- Filters all exact test/OOD matches (and 13-gram overlaps on auxiliary open prompts) out of the base rollout corpus $\mathcal{D}_{\text{base}}$ before diffusion training.
- Reports **both** full Chemistry test accuracy (`n=600`, for exact comparison with `arXiv:2610.02140`) and strictly decontaminated test accuracy (`n=593`, excluding the 7 upstream duplicates).

## 4. Exact Reproduction Commands
```bash
# Run full unit & integration test suite (21 tests)
uv run pytest

# Check GPU VRAM headroom on RTX 5070 8 GB
uv run python scripts/check_vram.py

# Launch real-time training & accuracy dashboard (http://127.0.0.1:8765)
uv run python -m dsft.training.dashboard_server

# Regenerate ALL tables, figures, LaTeX macros, and GitHub Pages JSON from raw results/
uv run python -m dsft.analysis.regenerate_all
```
