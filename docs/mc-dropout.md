# MC Dropout: method, evidence and next decision

Updated 18 December 2026. **Status: not selected for production; third model undecided.** **Our current RN50 dropout recipe reduced retrieval accuracy. Increasing inference from 20 to 100 passes recovered little of the gap. This is a result about one recipe, not evidence that MC Dropout must reduce accuracy or cannot work for CLIP.** The next step is a controlled architecture comparison before committing to full CC12M training.

The [matched feature-dropout pilot](uncertainty-evaluation.md#implemented-pilot-v1)
is now implemented but not run. It uses a single post-pooling feature dropout
site and local-checkpoint continuation; the historical results below describe
the separate 51-site spatial recipe. Neither candidate is validated for production.

## What MC Dropout estimates

- During training, dropout randomly removes activations and rescales surviving ones. The weights learn while exposed to these masks.
- Ordinary inference disables dropout. MC inference keeps the trained dropout active and evaluates the same input repeatedly with fresh masks.
- For classification, average the **probabilities**: `p_mean = mean_t softmax(logits_t)`. Averaging logits or embeddings gives a different estimator.
- Predictive entropy `H(p_mean)` measures overall predictive ambiguity. `H(p_mean) - mean_t H(p_t)` measures disagreement between sampled predictors, often interpreted as approximate epistemic uncertainty. Neither is automatically a calibrated probability of error.
- MC Dropout is an approximate Bayesian interpretation under modelling assumptions, not an exact posterior or a universal calibration guarantee. It stores one set of weights; inference cost increases with the number of passes. [Gal & Ghahramani, ICML 2016](https://proceedings.mlr.press/v48/gal16.html).

For CLIP, each pass produces similarities between normalized image and text embeddings, scaled by the learned temperature. The softmax distribution is **conditional on the supplied classes or retrieval gallery**. Changing the candidate set changes the probabilities and entropy. Transferable calibration across arbitrary zero-shot tasks remains a research objective.

## What our RN50 implementation actually does

Implementation: [dropout.py](../src/uncertainty_clip/dropout.py), [native trainer adapter](../src/uncertainty_clip/train.py).

```text
image → 3-convolution stem → 16 residual bottlenecks → attention pooling → image embedding
          dropout × 3          dropout × 48                 unchanged
text  → tokenizer → text transformer → text embedding       unchanged
                         ↓
              scaled cosine similarities
                         ↓
       per-pass softmax → average → prediction + uncertainty
```

- `Dropout2d(p=0.1)` after each of the three stem ReLUs and each of the three ReLUs in every bottleneck: **51 sites**.
- `Dropout2d` removes entire channels for each sample, sharing a mask over spatial locations. It is not elementwise dropout or attention dropout.
- The final activation in a bottleneck follows residual addition; its dropout therefore perturbs the combined residual and skip output.
- The visual attention pool and the text encoder have no added dropout. Text features are cached once in our evaluation; only image features vary. This estimates uncertainty from the chosen visual mechanism, not uncertainty in both encoders.
- Training uses the native OpenCLIP contrastive objective, with dropout active. The extension adds no trainable parameters and leaves parameter keys unchanged.
- During MC inference, `model.eval()` freezes BatchNorm and other evaluation behaviour; only visual `Dropout2d` modules are re-enabled. Previous modes are restored afterward. Calling `model.train()` globally would also change BatchNorm behaviour and is unsuitable here.
- The current adapter permits from-scratch training on a single process; pretrained initialization and multi-process dropout training are deliberately unsupported. It is a pilot implementation, not a finished production recipe.

**This placement has a real CNN precedent:** Google's Uncertainty Baselines implements ResNet50 with spatial dropout after its ReLUs. We adapted that pattern to OpenCLIP's ModifiedResNet, which has a different stem and attention pooling. This does **not** make its supervised medical-classification recipe a validated CLIP pretraining recipe. [Reference implementation](https://github.com/google/uncertainty-baselines/blob/main/uncertainty_baselines/models/resnet50_dropout_torch.py), [training baseline](https://github.com/google/uncertainty-baselines/blob/main/baselines/diabetic_retinopathy_detection/torch_dropout.py).

## Published precedents: what can we reuse?

| Work | Where stochasticity lives | Relationship to our project |
|---|---|---|
| **Gomez, Over the Top-1, UAI 2025** | Author's CLIP code sets attention dropout to 0.2 in **both visual and text transformers**, using pretrained OpenAI weights and 50 passes; confidence includes top-1 retrieval consistency | Direct CLIP retrieval precedent with code. It injects stochasticity after pretraining, rather than training our RN50 recipe. Visual code requires a ViT, so it cannot be copied directly into RN50. |
| **Brouwer et al., Adaptive Prompt Tuning, VISAPP 2025** | Trained cross-attention/FFN adaptation module with dropout 0.2, over CLIP ViT-B/16 features | CLIP MC precedent, but a supervised few-shot adaptation approach. Copying it would change our task and architecture. |
| **Google Uncertainty Baselines RN50** | Post-ReLU spatial dropout in a supervised ResNet50 | Closest implementation precedent for our visual CNN modification; does not validate dual-encoder contrastive learning. |
| **Shelmanov et al., How Certain is Your Transformer?, EACL 2021** | MC dropout for transformer uncertainty estimation, including computationally cheaper strategies | Useful for text-encoder methodology; not a CLIP dual-encoder training recipe. |

Sources: [Gomez paper](https://proceedings.mlr.press/v286/gomez25a.html), [author implementation showing dropout placement](https://github.com/lluisgomez/uCLIP/blob/main/eval_mscoco.py), [top-1 consistency implementation](https://github.com/lluisgomez/uCLIP/blob/main/confidence.py), [APT paper](https://publications.tno.nl/publication/34643998/U7FQGzJu/brouwer-2025-adaptive.pdf), [EACL paper](https://aclanthology.org/2021.eacl-main.157/), [EACL author code](https://github.com/s-nlp/certain-transformer).

**Architecture decision:** retain RN50 for now. Borrow the published evaluation ideas—particularly retrieval consistency—and test a smaller CNN dropout intervention against our existing 51-site intervention. No verified source above supplies a drop-in RN50 CLIP model pretrained with MC dropout matching our objective. A transformer attention-dropout example does not settle where dropout should go in a CNN. Pretrained dropout injection is a separate baseline, not interchangeable with trained MC dropout. APT reports maintaining accuracy, demonstrating that an accuracy penalty is not inherent to MC inference, but its results do not predict ours.

## Our completed RN50 experiments

All figures below are **Recall@1 percentages**, image→text / text→image. These are custom COCO one-caption retrieval pools, **not standard Karpathy/all-caption benchmarks**. One seed, 42; physical/global contrastive batch 128, AMP, from scratch, A100 40 GB. The dropout condition uses the 51-site `p=0.1` recipe.

| Training | Ordinary model | Dropout model, dropout off | Dropout model, MC20 | Dropout model, MC100 |
|---|---:|---:|---:|---:|
| 10,000 pairs, 10 epochs | 1.1 / 1.1 | 0.4 / 0.1 | 0.5 / 0.1 | Not run |
| 118,287 pairs, 20 epochs | **11.4 / 10.6** | 5.8 / 5.9 | 6.4 / 6.2 | **6.6 / 7.0** |

The full-COCO run evaluates 1,000 validation pairs. Relative to the ordinary model, MC100 loses **4.8 / 3.6 percentage points**. Relative to deterministic inference of the *same dropout-trained checkpoint*, it gains **0.8 / 1.1 points**. These answer different questions: training with dropout hurt under this recipe; MC averaging partly improved that weaker checkpoint.

| Full-COCO metric, image→text / text→image | Ordinary | MC100 | Interpretation |
|---|---:|---:|---|
| Negative log-likelihood ↓ | 4.797 / 4.854 | 5.038 / 5.064 | Worse probability assignment |
| ECE, 15 bins ↓ | 9.26% / 12.33% | 1.31% / 1.01% | Lower binning-based calibration error alone is insufficient |
| Entropy-ranked AURC ↓ | 0.806 / 0.831 | 0.887 / 0.891 | Worse selective risk; affected by the underlying accuracy gap |

- Full-COCO training: ordinary **3,946 s**, dropout **3,917 s**, about 66 minutes each. This is one short run, not evidence that dropout accelerates training.
- Image encoding for the 1,000-pair evaluation: MC20 **42.16 s**, MC100 **208.47 s**. Five times as many passes gave only **0.2 / 0.8 points** more R@1 than MC20.
- Low ECE can coexist with poor accuracy: a weak predictor can become less confident and match its low accuracy. Read ECE alongside NLL, reliability diagrams, accuracy and selective risk. We have not demonstrated useful transferable calibration.
- More passes reduce sampling noise; they do not repair representations that failed to learn. Small changes across pass counts require repeated evaluation/seeds before treating them as improvements.

Evidence: [tracked reports and full-COCO configuration](assets/mc-dropout-results.json), including source paths and SHA-256 hashes. Full local checkpoints/logs remain ignored and require a separate results archive.

### Earlier ViT history

The November held-out experiment used ViT-B/32, a different dropout setup and a custom 3,000-pair test pool. Ordinary seeds achieved **1.20–1.47% / 1.20–1.70%** R@1; their ensemble **1.90% / 2.07%**; dropout deterministic **1.23% / 1.23%**; MC30 **1.20% / 1.17%**. MC disagreement error-detection AUROC was **0.415 / 0.530**, not convincing. These results belong in the history and cannot be pooled with the RN50 comparison. [Saved report](../runs/heldout-performance/report.md).

## Why did performance worsen?

**Measured:** both deterministic and MC inference of the dropout-trained model lag behind the ordinary model. Therefore this is not explained solely by having too few MC passes. **Not measured:** the causal contribution of each item below.

| Hypothesis / limitation | Why it matters | Check that would resolve it |
|---|---|---|
| Dropout is too extensive or poorly placed | 51 channel-dropping sites perturb the full image encoder, including residual outputs; `p=0.1` is not automatically mild across a deep network | Same-budget no-dropout, existing recipe, and one late feature-dropout condition; then tune rate only if needed |
| Learning schedule / regularization mismatch | Identical schedules compare fixed budgets, but dropout can need a different optimum; the existing results do not show matched convergence | Compare training/validation curves and a small predeclared schedule extension |
| BatchNorm interaction | Training uses minibatch statistics while MC uses frozen running statistics; disabling dropout can additionally shift feature variance | Verify buffers stay frozen during MC; inspect activation statistics before proposing any BN recalibration |
| Contrastive batch 128 | The learning problem and negative set differ from the later effective-1024 plan | Repeat the selected comparison with matched effective contrastive batch and optimizer schedule |
| Limited data / weak representations | The ordinary COCO model itself is weak; one small supervised-caption corpus is not large-scale pretraining | A stronger baseline and held-out task suite; do not assume CC12M will close the gap |
| One seed / custom candidate pool | Ranking metrics fluctuate; one caption per image omits other valid matches | Multiple seeds and standard multi-positive retrieval evaluation |

Dropout/BatchNorm variance mismatch is a documented CNN concern, but that literature does not prove it caused our MC result; keeping dropout active changes the situation relative to ordinary dropout-off inference. [Li et al., CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Li_Understanding_the_Disharmony_Between_Dropout_and_Batch_Normalization_by_Variance_CVPR_2019_paper.html).

The later effective-1024 throughput measurements were **hardware benchmarks**, not an improved dropout-quality experiment. OpenCLIP's cached-feature accumulation replays forwards; our inspected implementation does not replay dropout RNG states, and BatchNorm is updated during both training-mode passes. Audit this before claiming equivalence to a single 1,024-sample forward or a distributed batch. It is a method question, not a demonstrated explanation for the earlier non-accumulated COCO result.

## Smallest useful next experiment — proposed, not launched

1. Keep the ordinary RN50, existing spatial-dropout recipe and one **late image-feature dropout before normalization** candidate; train each under the same split, seed, effective contrastive batch and schedule. The late intervention is a proposed ablation, not an established CLIP architecture.
2. Verify selective MC mode, unchanged BatchNorm buffers, stochastic predictions, normalized embeddings, temperature and probability aggregation. If using cached-feature accumulation, settle mask/BatchNorm semantics first.
3. Use 20 passes initially; assess sampling stability before paying for 100. Cache deterministic text features only for a visual-only method. If text dropout is introduced, resample that encoder too.
4. Report ordinary-vs-dropout training effects separately from deterministic-vs-MC inference effects. Include R@1/R@5, NLL, ECE/reliability, entropy and disagreement error AUROC, top-1 consistency, and risk–coverage curves. Compare selective performance while accounting for accuracy differences.
5. Replicate the selected recipe across seeds before full CC12M. Keep final test data out of architecture/rate selection. Do not equate retrieval success with transferable zero-shot calibration.

The target remains three RN50 models. **Only two ordinary seeds (42/43) have a fixed production recipe; the third model is undecided.** A validated dropout variant remains a research candidate. The automatic three-baseline launcher has been removed. Each run now uses the native training entrypoint with explicit settings. Storage planning is separate: see [WebDataset](webdataset.md) and [dataset comparison](dataset-comparison.md).

The [training audit](training.md) records current input handling, parameter review
and the native accumulation/temperature checks. The accumulation issue is separate
from the earlier COCO degradation, which used accumulation 1.
