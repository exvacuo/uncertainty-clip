# Deciding whether MC dropout is useful

Status: protocol proposal; no new MC model or job launched. The ordinary RN50
seed-42 baseline completed 32 CC12M epochs. Our earlier 51-site spatial-dropout
recipe reduced COCO accuracy and is not a validated full-scale recipe.

## Model decision before another full run

- RN50: compare a matched ordinary control and a dropout-trained candidate in a
  bounded pilot. The smaller late-feature intervention remains a proposal, not
  an established architecture. Keep data, activation, initialization, batch,
  optimizer, update budget and evaluation pool matched. Compare the existing
  spatial recipe only as a separate condition.
- A strong-baseline continuation pilot is a possible lower-cost experiment:
  initialize both conditions from the same trained checkpoint, use fresh matched
  optimizer states, and train one without dropout and one with dropout. Label
  this explicitly as fine-tuning; it does not establish a from-scratch recipe.
  The current MC adapter rejects pretrained initialization and would need a
  deliberate change before this route is executable.
- Pretrained ViT: reproducing uCLIP is a separate, training-free reference. It
  applies attention dropout in both encoders and does not provide our RN50
  from-scratch training recipe.
- Do not launch another multi-day MC pretraining run until placement and the
  pilot protocol are chosen. No architecture has been changed by this document.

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
