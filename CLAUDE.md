# thesis-smoketests

Public research repo (github.com/umairs5/thesis-smoketests) with two smoke tests. Each one asks whether a single new operator
is worth a full thesis chapter.

## The two ideas

**Status (2026-12-13): D2 is the thesis direction; D1 is dropped.** D1's notebook 01 came back BORDERLINE, and
post-hoc diagnostics showed that with subtractive dither the proposed curve only ties a log curve, so the
high-resolution theory does not describe the instrument. D1 code stays for the record; build nothing new for it.

**D1 "compander": sensitivity-optimal ADC companding.** When RAW sensor data is captured
at very low bit depth (e.g. 2–6 bits), the companding curve decides which intensities
get quantization levels. This test shapes that curve by the frozen DINOv2 encoder's
sensitivity to input intensity, so levels go where errors cost the encoder the most. It
is compared against standard curves (uniform, gamma/log, distribution-only optimal)
through frozen-DINOv2 feature MSE (notebook 01) and downstream detection (notebook 02).

**D2 "lcpf": Lens-Consistent Position Fields.** Qwen2.5-VL assigns vision tokens 2-D
positions on the pixel grid, which is wrong for fisheye images. LCPF assigns positions
that follow the lens geometry instead. The model stays frozen (Qwen2.5-VL-3B). Notebook
03 checks that the evaluation instrument is sound before notebook 04 runs the main
comparison.

## The rule

**No off-the-shelf glue: the only contribution is ONE operator. Everything else is a
fixed evaluation instrument. No heuristic thresholds between models.**

- D1's operator is the compander. D2's operator is the position field.
- Encoders, LLMs, datasets, prompts, metrics and pipelines are fixed instruments. Do not
  tune them per method, and do not add learned adapters, extra heads or extra losses to
  "help" the operator.
- Nothing hand-tuned may sit between models (no confidence cutoffs, no per-method score
  calibration, no fudge factors). Every method goes through the same instrument code path.

## Execution model

- Code is written locally in VS Code. **Claude cannot run GPU cells.** GPU work runs on
  Google Colab under a second Google account (Umair's), via the Colab VS Code extension
  kernel or the browser.
- Pure logic lives in `src/` and is unit-tested locally on CPU with tiny inputs
  (`pytest`, numpy + CPU torch). Heavy work lives in `notebooks/`.
- **Cell 1 of every notebook** (generated from `scripts/build_notebooks.py`; keep it identical):
  1. clones or updates this repo from GitHub (public repo: no token needed; never put tokens
     or secrets in code or notebooks; if one is ever needed, read it from Colab Secrets);
  2. pip-installs `requirements-colab.txt` (pinned; torch/numpy/scipy come from the Colab
     image and are logged, not reinstalled);
  3. seeds everything, detects the GPU: L4/A100/H100 → bfloat16; T4 → float16 with a printed
     warning; anything else → error;
  4. mounts Google Drive and resolves the run dir
     `/content/drive/MyDrive/thesis_smoketests/<exp>/<timestamp>/`;
  5. logs library versions, GPU name, git commit and seed to `<run>/sessions/<ts>.json`.
- **The last cell prints ONE compact JSON line** (marker key `THESIS_SUMMARY`) with all metrics
  and the Go/No-Go verdict, and writes `summary.json`. `python scripts/extract_summary.py <nb>.ipynb`
  copies it into `results/`.
- **Resumable:** a run is finished once `summary.json` exists. If an unfinished run with the
  same config hash exists, cell 1 resumes it. Every expensive stage caches its output under
  the run dir via `src.common.io.cached_json` / `cached_npz` and skips work that is already done.
- **Seeds are fixed** (`SEED = 0` in cell 1; `src.common.seeding`). Never draw randomness without
  an explicit seed or `np.random.Generator`.

## Layout

```
src/common/     seeding, io (atomic + cached), paths (Drive, resumable runs), gpu, env, stats, summary
src/compander/  D1: curves (operator + baselines), quantize (encode/decode/D(g)), raw (NEF -> 4 planes),
                isp (fixed differentiable ISP), unprocess (synthetic RAW fallback), pascalraw (data),
                records (ImageRecord on the integer code grid), sensitivity (DINOv2 + Hutchinson probes),
                evaluate (curve sets, code LUTs, metrics), pipeline (per-image steps), plots,
                criteria.py (Go/No-Go decision), diagnostics (post-hoc checks of notebook 01, no verdict)
src/lcpf/       D2: lens (fisheye warp, rectify, Kannala-Brandt, box transform), data (benchmarks,
                prompt, letter parser, image cache), positions (the LCPF operator), qwen_hooks (RoPE
                hooks), qwen (load/generate), conditions (pixels + position fields per condition), instrument
                (metrics), runs (reuse of finished runs' predictions), lora (notebook 06 LoRA probe),
                tangent (notebook 08 tangent-plane mosaics), figures, criteria.py (Go/No-Go decisions)
notebooks/      01_compander_feature_mse, 02_compander_detection, 03_lcpf_instrument_check, 04_lcpf_main,
                05_lcpf_k_sweep, 06_lcpf_lora_probe, 08_tangent_patch_smoketest
scripts/        build_notebooks.py, extract_summary.py, download_pascalraw.py, diagnose_compander.py,
                attribute_compander.py (notebook 01 post-hoc diagnostics)
scripts/notebook_cells/  stage cells per notebook (percent format), compiled into notebooks/*.ipynb
tests/          pytest, CPU only
results/        downloaded run summaries (JSON)
```

Local dev: `python -m venv .venv`, activate it, `pip install -r requirements-dev.txt`, `pytest`.

## Data notes

- **PASCAL RAW** (official: Stanford Digital Repository, purl.stanford.edu/hq050zr7488, CC BY-NC-SA 3.0).
  The only full-res distribution is a ~148 GB .tar.gz split into 14 parts; there are no per-file links.
  Archive order: annotations/ -> jpg/ (600x400) -> original/jpg/ (full-res, ~42 GiB) -> RAW; reaching
  image 1500's NEF means streaming ~75 GiB (~1 h at ~21 MiB/s). `scripts/download_pascalraw.py` streams it once and
  keeps all annotations plus only the selected NEFs. The README's code repos (bitbucket.org/pascalraw/*)
  are gone (HTTP 410) and no official split ships with the annotations, so the 300 calibration +
  300 test split is a fixed-seed random selection (`split.json`). Annotation boxes are in the
  600x400 (10x downscaled) frame and must be rescaled to the RAW frame.
  All 300 test images share one camera white balance (R 2.449, B 1.051 vs G), so the fixed ISP clips R above
  x ≈ 0.408 and B above x ≈ 0.952 on every image (D1 calibration: R bins 27–63 have S = 0; measured 2026-12-13).
  Annotations are saved as one `annotations.json` (thousands of small files on Drive are slow).
  stacks.stanford.edu never answers the default `Python-urllib` User-Agent; all downloads go through
  `src.common.io.download_file` / `USER_AGENT`. The server throttles each connection (~1.5 MiB/s on Colab), so the archive is fetched as
  16 parallel 16 MiB Range chunks, each verified (206, exact range, exact length) and retried.
- **CV-Bench**: HF `nyu-visionx/CV-Bench`, config `2D`, pinned revision in `src/lcpf/data.py`
  (650 Relation + 788 Count; we sample 300 + 300 with a fixed seed).
- **What'sUp**: official Drive IDs from the authors' loader (github.com/amitakamath/whatsup_vlms).
  Left/right pool = Controlled_A (206) + Controlled_B (204) + COCO_QA_two_obj (279, images from
  images.cocodataset.org) = 689; we sample 300 left + 300 right. The first caption is always the
  correct one in the raw JSON, so options are shuffled per item (fixed seed).
- **Fisheye framing**: the spec's corner-to-corner equidistant warp at θ_max = 80° keeps only ~30% of
  the source image (mid-edges are cropped). `EquidistantFisheye.from_size(..., framing="contain")` keeps
  all content with black corners. The default is the spec ("corner"); which one the main test uses must
  be decided explicitly and recorded in the summary.
- Datasets live under `/content/drive/MyDrive/thesis_smoketests/data/` (`src.common.paths.DATA_ROOT`).

## D2: Qwen2.5-VL internals (transformers 4.57.6, read 2026-12-13)

Model: `Qwen/Qwen2.5-VL-3B-Instruct` @ `66285546d2b821cf421d4f5eb2576359d3770cd3`. ViT: patch 14, 2x2 merger,
head_dim 80, window 112 px (4x4 merged tokens), full attention in blocks 7/15/23/31. LLM: head_dim 128,
rope_theta 1e6, mrope_section [16, 24, 24] (t/h/w), tokens_per_second 2.
- ViT `rot_pos_emb(grid_thw)`: integer (h, w) per patch, ordered by 2x2 merge block; then a **table lookup**
  `outer(arange(max_grid), inv_freq)[pos_ids]` (20 freqs for h ‖ 20 for w, duplicated to 80). Float positions
  cannot go through the table: LCPF computes `outer(pos, inv_freq)` directly (identical for integer pos).
- `get_window_index` permutes merge units into windows; `forward` applies the same permutation to hidden states
  and rotary embeddings and undoes it after the merger. Replacing position values keeps window logic intact.
- LLM `Qwen2_5_VLModel.get_rope_index`: image tokens get (t, h, w) = (0, arange(gh/2), arange(gw/2)) + offset;
  following text starts at max id + 1. Called from both `forward` and `prepare_inputs_for_generation` (single
  patch point). It allocates `position_ids` with `input_ids.dtype` (int64), so **float ids are truncated there**;
  downstream (`torch.cat` with text ids, `rope_deltas`, `Qwen2_5_VLRotaryEmbedding` = fp32 outer product) floats
  survive. A patched `get_rope_index` must allocate float.
- Operator conventions (`src/lcpf/positions.py`, approved 2026-12-13): the scale s uses J̃ = ∂q/∂g with g the
  default grid coordinates (so k = ∞ gives s = 1 and the default grid bit-exactly); merged-token LLM ids are
  (mean of the 4 patch positions − 0.5) / 2; text ids and rope_deltas stay stock (only intra-image geometry
  changes). Hooks: `src/lcpf/qwen_hooks.py` (`position_hooks`, `mode_fields`).

### D2 follow-up, notebook 08 (tangent-plane patch sampling, "locally rectified tokens")

Spec from Umair 2026-12-14. `src/lcpf/tangent.py`. Qwen2.5-VL turns every 28 x 28 block of its processor-size
image (smart_resize, multiples of 28) into one LLM token, so the mosaic is built directly at that size: slot (r, c)
is a 28 x 28 pinhole view of the fisheye on the tangent plane of the slot's ray. Same size and token grid as B
(CPU-tested against transformers' Qwen2VLImageProcessor).
- Slot rays: `G_grid` = the fisheye pixel-grid ray of the slot centre; `G_esa` = slot offsets read in a Lambert
  azimuthal equal-area plane (equal solid angle per slot) scaled so R(θ_max) is the fisheye radius of θ_max.
  Note: an equidistant fisheye already samples the periphery θ/sinθ times more densely per steradian (1.42 at 80°),
  so G_esa moves slots towards the centre (60-80° band: 102 vs 120 slots for 640 x 480), not outwards.
- Tangent basis: yaw then pitch (e_x horizontal, no roll; image-aligned up). Neighbouring frames differ by < 20°
  inside the content (largest for steep rays near the top/bottom of the cap). Pitch: isotropic, matched to the slot's
  solid angle (G_grid: its fisheye footprint; G_esa: the equal per-slot solid angle). Bilinear sampling (cv2.remap).
- CPU checks: pinhole lens centre tile reproduces the pixels exactly; no flips/rotations; local line curvature
  ~30x lower than raw fisheye. Visual check `results/nb08_samples.png` (5 CV-Bench images): correct orientation;
  strong seams beyond ~50° (isotropic tiles vs the anisotropic fisheye footprint overlap tangentially and leave
  radial gaps); the global layout stays fisheye-shaped.
- Conditions on notebook 04/05's 1,200 test items: A clean, B fisheye, F rectified 75°, G_grid, G_esa, H_lcpf
  (G_grid + LCPF k = 1.5). A, B (notebook 04) and F (notebook 05, `test/`) are reused only when the session's GPU and
  dtype equal the reference run's (T4 fp16); otherwise they are recomputed in this run's precision.
- Verdict (`decide_tangent`, rule by Umair): best = most accurate of G_grid/G_esa/H_lcpf. NO-GO if best gains < 5 pp
  over B overall; GO if best is within 2 pp of F overall AND >= 5 pp above F on the edge slice; else BORDERLINE. Edge
  slice: θ > 60° needs object boxes (none exist), so the Rectification-Drop slice (A correct, F wrong) is used. F is
  0% on that slice by construction (and the slice is selected on F's errors), so the edge condition is nearly
  automatic; the binding criterion is "within 2 pp of F overall".
- Result (L4, bf16, run `tangent_patch_smoketest/20261213T230534Z`; A/B/F recomputed in bf16): **NO-GO**.
  A 84.3%, B 60.2%, F 72.8% (bf16 reproduces the T4 fp16 numbers within 0.3 pp). G_grid 59.0% (−1.2 pp vs B, p = 0.29),
  G_esa 58.3% (−1.8 pp, p = 0.10), H_lcpf 64.3% (+4.1 pp vs B, p = 9e-5; −8.5 pp vs F, p = 1e-13). Rectification-Drop
  slice (n = 165): B 16.4%, G_grid 17.6%, G_esa 18.8%, H_lcpf 17.6%, i.e. tangent tokens recover no more than plain
  fisheye. Locally rectified tokens alone do not help (seams cancel the unbending); LCPF on top adds +5.3 pp over G_grid.

## Coding rules

- Type hints on every function signature. Small, pure functions. Side effects (IO, GPU,
  Drive) stay at the edges, mostly in notebooks.
- **NO silent fallbacks.** If a dataset, checkpoint, secret, GPU or function is missing,
  raise with a clear message and stop. Ask the user. Never substitute a default, a smaller
  model, a different dataset, CPU instead of GPU, or a `try/except: pass`.
- Every new pure function gets a CPU unit test with tiny inputs.
- Notebook stage cells stay thin: they call `src/` functions, cache results, and put headline
  numbers into `METRICS`.
- Edit notebooks only via `scripts/build_notebooks.py` (cell 1, config) and
  `scripts/notebook_cells/<notebook>.py` (stage cells), then `python scripts/build_notebooks.py --force`.
  A test checks the .ipynb files against these sources; `tests/test_notebook01_dry_run.py` executes
  notebook 01 end to end on CPU with a stand-in encoder.
- Feature-space instruments run in fp32 with TF32 off (small MSEs at high bit depth would otherwise sit
  on a bf16/TF32 noise floor); the GPU dtype from cell 1 is for large models (Qwen).
- Statistics: paired tests on the same items (`src.common.stats.mcnemar`,
  `paired_bootstrap_diff_ci`). Report CIs, not just point estimates.
- Don't download data or checkpoints in local code. Never commit data, checkpoints, `.env`
  or tokens.
- Pins go in `requirements-colab.txt` / `requirements-dev.txt`. Any new dependency is pinned.

## Go/No-Go criteria

<!-- To be filled by later prompts. src/compander/criteria.py and src/lcpf/criteria.py must
     implement exactly what is written here; until then they raise NotImplementedError. -->

### D1 compander, notebook 01 (frozen DINOv2 ViT-S/14-reg, patch-feature MSE)

Implemented in `src/compander/criteria.py`. Point estimates decide; 95% bootstrap CIs are reported.

- **GO_A**: at B = 4 the proposed curve lowers mean patch-feature MSE by ≥ 20% vs the better (on
  the test set, i.e. the stronger baseline) of {log with calibration-selected μ, γ with
  calibration-selected γ}. Gain = 1 − MSE_proposed / MSE_baseline.
- **GO_B**: proposed-curve MSE ratios MSE(3)/MSE(4) and MSE(4)/MSE(5) both lie in 4 ± 30% = [2.8, 5.2]
  (the 2^{−2B} law).
- **Verdict**: GO = GO_A and GO_B. NO-GO = gain < 10%. Anything else = BORDERLINE (reason lists which
  criterion failed).
- Reported, not decisive: gain vs density-only (isolates the effect of S), OLS slope of log2(MSE) vs B
  for the proposed curve (theory −2), Pearson r of predicted D(g) vs measured MSE over 5 curves x 4
  bit depths (raw and log10), curve L1 distance for K ∈ {4, 8} vs K = 16, elapsed time per stage.
- Budget: ≤ 4 L4-hours.

### D1 compander, notebook 02 (detection)

_TBD_

### D2 lcpf, notebook 03 (instrument check)

Implemented in `src/lcpf/criteria.py:decide_instrument`. 200 What'sUp left/right items (clean images,
balanced left vs right, fixed seed), frozen Qwen2.5-VL-3B-Instruct, greedy, max_new_tokens = 8,
min_pixels = 256·28², max_pixels = 1280·28².
- Pre-check (hard stop): `default` hooks must reproduce the stock prefill logits on 3 images (difference no
  larger than a stock rerun).
- **GO** (hook is live): mirror_w on the ViT (w → gw−1−w) changes ≥ 30% of answers vs default (an
  unparsable answer on one side counts as a change). Reference: arXiv 2611.14060 reports 47.0% for 3B.
  **NO-GO**: STOP, the hook is not live; do not run notebook 04.
- Reported: accuracy per condition (bootstrap CI, unparsable count), LLM-only mirror change rate,
  left/right side-flip rate, McNemar vs default.

### D2 lcpf, notebook 04 (main test)

Implemented in `src/lcpf/criteria.py:decide_main` (metrics: `src/lcpf/instrument.py:main_metrics`, conditions:
`src/lcpf/conditions.py`). 1,200 items: CV-Bench 2D 300 Relation + 300 Count, What'sUp 300 left + 300 right
(fixed seed). Frozen Qwen2.5-VL-3B-Instruct, greedy, max_new_tokens = 8, min_pixels = 256·28², max_pixels = 1280·28²
for every condition. Equidistant fisheye, θ_max = 80° at the source corner, framing **"contain"** (decided
2026-12-13: whole source visible, black corners; LCPF saturates beyond θ_max).
- Conditions: A clean pinhole; B fisheye + default positions; C LCPF k = 1.1 (ViT + LLM); D LCPF k = 2 (ViT + LLM);
  E LCPF k = 2 (ViT only); F rectified pixels (pinhole view, corners at θ = 60°). Non-LCPF conditions run the stock
  model (no hooks). Not run (Prompt 6 "if time allows"): k sweep, continuous vs rounded ids.
- G = Acc(A) − Acc(B). Best LCPF = highest overall accuracy among C, D, E. Recovery = (Acc(best) − Acc(B)) / G.
- **NO-GO**: G < 5 pp, or every LCPF condition within ±1 pp of B. **STRONG-GO**: recovery ≥ 50% and McNemar
  (best vs B) p < 0.05. **GO**: recovery ≥ 25% and p < 0.05. Otherwise **BORDERLINE**: write (do not run) the LoRA
  probe script (rank 16, 5k warped COCO caption/VQA samples, with vs without LCPF, ~3 L4-hours); Umair decides.
- Reported: accuracy per condition and task group (bootstrap CI, unparsable), paired diff + McNemar of every
  condition vs B, G and recovery per group, example images per pixel type (`<run>/examples/`).
- θ-bins (Prompt 6) are not computed: neither benchmark has object boxes (CV-Bench 2D `bbox` is None, checked
  2026-12-13). Reported instead: damage split, i.e. among items correct on A but wrong on B the share the best LCPF
  answers correctly, and among items correct on both the share it gets wrong.
- Notebook 03 result (T4, fp16, 2026-12-13): GO, ViT mirror changed 85.5% of answers, LLM mirror 0.0%. The LLM
  image ids look inert for left/right, so D vs E is expected to be close.
- Result (T4, fp16, run `lcpf_main/20261213T153137Z`): BORDERLINE. G = 24.1 pp; C (k = 1.1) +4.2 pp, p = 1e-4,
  recovery 17%; D/E (k = 2) about 0; F (rectified 60°) −9.8 pp vs B.

### D2 lcpf, notebook 05 (k and rectification chosen on dev, confirmed on test)

Notebook 04's BORDERLINE had a strong k trend (k = 2 ≈ 0, k = 1.1 = +4.2 pp), and its rectification baseline was a
single 60° view. Notebook 05 chooses both on a **dev split disjoint from notebook 04's 1,200 test items** (balanced
remainder: up to 150 per CV-Bench task and per What'sUp side), then evaluates only the two chosen conditions on
the test items.
- Dev conditions: A, B, LCPF k ∈ {1.5, 1.3, 1.2, 1.1, 1.05, 1.0} (ViT + LLM), rectified views with corners at
  θ ∈ {60°, 70°, 75°}. Selection: highest dev accuracy; ties go to the earlier grid entry (milder k, 60° view).
- Test: A and B are reused from notebook 04 (`src/lcpf/runs.py` refuses unless items, conditions, instrument
  settings, GPU and dtype all match; `reference_run: None` recomputes them).
- Verdict: the same rule as notebook 04 (`decide_main`), with the dev-chosen k as the only LCPF condition.
  Also reported: dev accuracy and recovery for every k and view, and LCPF vs the dev-chosen rectification (paired).
- Result (T4, fp16, run `lcpf_k_sweep/20261213T175252Z`): BORDERLINE. Dev chose k = 1.5 (tied 1.3; k -> 1 got worse)
  and rect 75°. Test: LCPF k = 1.5 +1.8 pp (p = 0.042), recovery 7.3%; rect 75° +12.9 pp, recovery 54%, beats LCPF by
  11.2 pp (p = 3e-19). Caveat: the synthetic fisheye is a warped pinhole image with corners at 80°, so a 75° pinhole
  view nearly inverts it; real > 180° lenses cannot be rectified to one view without losing the periphery.

### D2 lcpf, notebook 06 (LoRA probe; written per Prompt 6's BORDERLINE branch, run only after Umair decides)

Three arms differ only in the position field: **default** grid (condition B), **FishRoPE** (closest prior work,
Ahuja et al., arXiv 2604.10391), **LCPF** with notebook 05's dev-chosen k (`lcpf_k` in the config; the notebook
refuses to run while it is None). Each arm: fresh base model -> zero-shot answers on notebook 04's 1,200 fisheye test
items -> LoRA (rank 16, alpha 32, dropout 0.05, on ViT `qkv` + LLM `q_proj`/`v_proj`, identical init) on the same
5,000 fisheye-warped COCO train2017 captions (prompt "Describe this image in one sentence.", 1 epoch, AdamW 2e-4,
warmup 5% + cosine, grad accumulation 8, gradient checkpointing) -> adapted answers. Needs bf16 (L4/A100); refuses
fp16. Resumable mid-training (adapter + optimizer + scheduler every 1,000 examples). Budget ~3-3.5 L4-hours.
- FishRoPE, reproduced literally (paper Eqs. 1-4, read 2026-12-13): per patch centre, θ from the lens model and
  φ = atan2(v − c_y, u − c_x) ∈ [−π, π], in radians, unscaled; half of each q/k rotated by θ·ω, half by φ·ω,
  ω_i = 10000^(−2i/(d/2)). Qwen's ViT RoPE has the same equal split and frequencies, so θ fills the h slot and φ the
  w slot. Unspecified in the paper and kept literal: no θ scaling, no handling of φ's wrap at ±π. LLM ids default
  (FishRoPE defines encoder positions only). It is NOT the default grid: (θ, φ) is a polar position map.
- Verdict (`decide_lora`, approved by Umair 2026-12-13): GO if adapted LCPF beats adapted default and adapted
  FishRoPE (paired diff > 0, McNemar p < 0.05 each); NO-GO if adapted LCPF is not > 1 pp above adapted default;
  otherwise BORDERLINE. Interpretation: a NO-GO here kills the trained angle only if notebook 05's training-free
  recovery also misses 25%. Reported: zero-shot and adapted accuracy per arm and task, paired comparisons between
  arms in both phases, adaptation gain per arm, training loss.
- Safeguards: (1) every COCO image used anywhere in CV-Bench (`source_filename` /coco/val2017/<id>.jpg) or What'sUp
  (val2017) is excluded from the train2017 caption samples, and the overlap counts are logged
  (`train_overlap_check`); train2017 and val2017 are disjoint by construction, so 0 overlap is expected.
  (2) answer-format health per run and task group (unparsable rate, strict bare-letter rate, mean answer length)
  and its drift adapted − zero-shot per arm (`answer_format`, `format_drift_adapted_minus_zeroshot`), to catch
  caption fine-tuning changing the answer format.
