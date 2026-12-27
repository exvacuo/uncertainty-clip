# Deciding whether MC dropout is useful

Status: pilot and ImageNet evaluator implemented and locally tested; no new MC
model or job launched. The ordinary RN50
seed-42 baseline completed 32 CC12M epochs. Our earlier 51-site spatial-dropout
recipe reduced COCO accuracy and is not a validated full-scale recipe.

## Model decision before another full run

- RN50: compare a matched ordinary control and a dropout-trained candidate in a
  bounded pilot. The smaller late-feature intervention is implemented as an experimental
  candidate, not an established architecture. Keep data, activation, initialization, batch,
  optimizer, scheduled update budget and evaluation pool matched. Compare the existing
  spatial recipe only as a separate condition.
- The implemented pilot uses a strong-baseline continuation:
  initialize both conditions from the same trained checkpoint, use fresh matched
  optimizer states, and train one without dropout and one with dropout. Label
  this explicitly as fine-tuning; it does not establish a from-scratch recipe.
  The adapter now permits local-checkpoint initialization for feature dropout;
  spatial dropout retains its from-scratch restriction.
- Pretrained ViT: reproducing uCLIP is a separate, training-free reference. It
  applies attention dropout in both encoders and does not provide our RN50
  from-scratch training recipe.
- Do not launch another multi-day MC pretraining run until the bounded pilot
  establishes an acceptable accuracy cost and useful uncertainty. The feature
  intervention is experimental and has not been validated on a GPU.

## Minimum comparison

Use the same examples, prompts, preprocessing and candidate sets throughout:

1. Ordinary CLIP: confidence from maximum softmax probability, entropy and cosine
   similarity to the best match.
2. Dropout-trained model with dropout disabled: isolates the effect of training
   with dropout on accuracy and confidence.
3. The same dropout-trained checkpoint with MC inference: isolates the effect
   of sampling. Start with 20 passes and measure stability before increasing it.

Average per-pass probabilities, not logits or embeddings. Report predictive
entropy and entropy-based disagreement separately. Variation across passes is
not evidence of useful uncertainty by itself. In RN50 visual-only MC mode, freeze
BatchNorm and cache deterministic text features. For methods with text dropout,
resample the text encoder/class prototypes too.

## First evaluation: zero-shot classification

ImageNet provides a clear correct/incorrect label and a fixed 1,000-class task.
Use the existing 80-prompt protocol and all examples; record the exact checkpoint.

| Question | Report | Evidence of usefulness |
| --- | --- | --- |
| Does prediction quality survive? | Top-1/top-5 accuracy | Accuracy cost is stated alongside uncertainty gains |
| Are mistakes assigned higher uncertainty? | Error-detection AUROC/AUPRC; error prevalence | Better than ordinary confidence scores on the same task |
| Does abstention help? | Risk–coverage curves, AURC, risk at fixed coverage | Lower error among retained predictions; report absolute risk and accuracy-adjusted comparisons |
| Are probabilities useful? | NLL, multiclass Brier, reliability diagrams and fixed-bin ECE | Improvements beyond a lower ECE alone |
| Is MC worth its cost? | 1/5/20-pass runtime and stability | Gains justify the extra inference cost |

Bootstrap paired differences by image, and repeat training comparisons across
seeds before strong conclusions. Different base accuracies/error prevalences
confound uncertainty-score comparisons; include within-checkpoint deterministic
versus MC comparisons and account for those differences in selective-risk results.

## Retrieval and transfer

- On COCO, count any associated caption as correct for image-to-text retrieval.
  Report R@1/5/10, uncertainty-based error detection and risk–coverage in both
  directions. Include top-1 consistency as a published CLIP uncertainty baseline.
- Keep the gallery fixed: softmax probabilities and entropy depend on its contents
  and size. Do not equate retrieval scores with universally calibrated confidence.
- Select architecture/rate/pass count on development data; leave COCO test out of
  those decisions. ImageNet has already been used for benchmark reporting; do not
  describe it as a wholly unseen test after using it to tune the method.
- A transferable-calibration claim needs held-out tasks/datasets and shifts after
  freezing the method. Fitting temperature separately on each evaluation dataset
  measures task-specific calibration, not transfer without refitting.

## Decision rule

Predeclare the acceptable accuracy and compute cost for the intended application.
Promote MC only if it improves useful error detection/selective prediction or
probability quality relative to simple ordinary-model confidence, with uncertainty
intervals and the accuracy cost shown. Reject a result that only lowers ECE while
worsening accuracy, NLL and selective risk, as happened in the earlier COCO pilot.
No universal numerical acceptance threshold has been established for this project.

## Sources

- [Gal & Ghahramani, ICML 2016](https://proceedings.mlr.press/v48/gal16.html):
  approximate Bayesian interpretation of dropout under modelling assumptions.
- [Gomez, UAI 2025](https://proceedings.mlr.press/v286/gomez25a.html):
  training-free CLIP retrieval uncertainty, including top-1 consistency.
- [Ovadia et al., NeurIPS 2019](https://arxiv.org/abs/1906.02530):
  evaluating predictive uncertainty and calibration under dataset shift.
- [Our MC implementation and earlier results](mc-dropout.md).

## Implemented pilot v1

- Source: the completed seed-42 **epoch_32.pt**; both conditions start from identical
  weights with **fresh optimizers**. Original baseline/checkpoints stay unchanged.
- Data: **100 CC12M training shards**, selected with split seed **2027**, excluding
  all ten production holdout shards. Publisher counts and selected names are saved
  in `pilot.json`, with the initialization checkpoint SHA-256 and exact commands.
- Both conditions: RN50-quickgelu, two continuation epochs, physical batch 1,024,
  accumulation 1, eight workers, AMP, seed 42, AdamW LR **1e-5**, WD 0.1,
  betas .9/.999, epsilon 1e-8, warmup **100 updates**, cosine. All layers train.
- Candidate only: **one elementwise dropout layer, p=0.1**, after image attention
  pooling/projection and before L2 normalization. Text encoder gets no dropout.
  This is a fixed exploratory fine-tuning experiment, not the original 51-site
  spatial recipe or evidence for a new full from-scratch configuration.
- ImageNet: complete 50K/1K validation, 80 prompts, FP32 inference, batch 64.
  Evaluate original baseline, continued control, candidate dropout-off and
  candidate MC20. Each condition uses its learned logit scale; the scale is recorded.
  `--logit-scale NUMBER` can define a separate fixed-scale diagnostic, never a fit
  on these labels. Top-k rankings are scale-invariant, probability metrics are not.
- MC averages probabilities. NLL uses log-space mixture accumulation to avoid
  underflow. Entropy, mutual-information-style disagreement, and the fraction
  voting for the most common top-1 class are recorded per image. Visual-only
  dropout means class prototypes remain deterministic. BatchNorm buffers are checked.
- Actual native optimizer step counts are read from checkpoints and reported;
  AMP can skip updates, so compare those counts before treating scheduled budgets
  as identical completed optimization. No custom optimizer hooks are added.
- Output: `report.json`, compressed per-image summaries, risk/coverage metrics,
  error-positive AUROC/average precision, NLL/Brier/ECE, and image-paired bootstrap
  intervals for accuracy and confidence-based AURC differences. Tied scores use
  expected random tie selection; constant uncertainty cannot exploit class order.
  This does not measure OOD detection or cross-task calibration yet.
- ImageNet findings are exploratory benchmark results. No rate/architecture search
  or calibrator fitting uses these labels in this pilot. Replication across seeds
  and genuinely held-out tasks is still required before strong transfer claims.

From the repository root, when command submission is available on Hábrók:

```bash
export CLIP_PYTHON="$HOME/clip-openclip-main/.venv/bin/python"
sbatch scripts/slurm/habrok_mc_pilot.sbatch
```

This reserves one 96 GB RTX PRO 6000 for at most four hours. It runs both native
training commands sequentially, then evaluates their saved endpoints. No
multi-day training is submitted. The script refuses existing output names rather
than overwriting a previous pilot. Use `--name NEW_NAME` for an explicitly new run.
A timed-out/failed job preserves saved checkpoints and artifacts; automatic pilot
resume is not implemented.

Inspect inputs/commands without loading weights, training or writing outputs:

```bash
uv run --locked python scripts/run_mc_pilot.py \
  --data-dir /scratch/$USER/clip/data/cc12m \
  --initial-checkpoint /scratch/$USER/clip/runs/cc12m-rn50-v2-s42/checkpoints/epoch_32.pt \
  --imagenet-val /scratch/$USER/clip/data/imagenet/val \
  --logs /scratch/$USER/clip/pilots --dry-run
```

The dry run needs prepared local catalogues and shard paths. The actual run also
checks the initialization epoch. If evaluation fails after training finishes,
rerun `python -m uncertainty_clip.evaluate_uncertainty` with the saved control and
feature checkpoints and a fresh output directory; no retraining is required.
Interactive SSH/job submission remained disabled during implementation; SFTP
alone cannot submit this job. No claim is made that the pilot has run on a GPU.
