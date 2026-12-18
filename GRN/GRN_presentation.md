---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section { font-family: Arial, sans-serif; padding: 36px 52px; color: #152a42; }
  h1 { font-size: 36px; }
  h2 { font-size: 31px; margin-bottom: 8px; }
  p, li { font-size: 23px; }
  img { object-fit: contain; max-width: 100%; }
  small { font-size: 15px; }
---

# GRN and continuous diffusion

Internal mechanisms, speed and output quality

![height:360](grn_presentation_assets/01_cover.png)

<small>Technical study • Updated 18 December 2026 • Companion: GRN_presenter_study_notes.md</small>

<!-- 01. Cover. See notes for 15-, 22- and 30-minute routes. -->

---

## 01b · GRN: background and motivations

**Generative Refinement Networks for Visual Synthesis · ByteDance, 2026**

Jian Han · Jinlai Liu · Jiahuan Wang · Bingyue Peng · Zehuan Yuan

[Original paper](https://arxiv.org/abs/2604.13030) · [HTML v2](https://arxiv.org/html/2604.13030v2) · [PDF v2](https://arxiv.org/pdf/2604.13030v2) · [Official code](https://github.com/bytedance/GRN)

![height:245](grn_presentation_assets/01b_background.png)

<small>First submitted 14 April 2026; v2 revised 7 July 2026. Diagram summarizes the authors’ motivations and proposed responses, not universal limitations of every competing model. Adaptive budgeting is per sample; our released-path T2I adapter uses fixed rounds.</small>

---

## 02 · Both pipelines repeatedly update a visual representation

![height:420](grn_presentation_assets/02_pipeline.png)

**The state and update rule distinguish the mechanisms.**

<small>Scope: common continuous latent diffusion / flow models. Local GRN source and [Diffusers](https://huggingface.co/docs/diffusers/api/schedulers/overview).</small>

---

## 03 · Continuous diffusion updates latent values through a scheduler

![height:420](grn_presentation_assets/03_diffusion.png)

Typical training: regress continuous noise / velocity / clean-latent targets.

<small>[Scheduler reference](https://huggingface.co/docs/diffusers/api/schedulers/overview). Diagram abstracts model-specific solvers.</small>

---

## 04 · GRN samples labels and constructs the next input map

![height:420](grn_presentation_assets/04_grn.png)

`next_state = where(selection_mask, predicted_labels, original_random_labels)`

<small>Training: clean-label cross-entropy from corrupted label maps. Selection remains random. Local source, explained in notes §04.</small>

---

## 04b · The paper illustrates filling, retaining and resetting labels

![width:1120](grn_presentation_assets/paper_fig4_framework.png)

**Pink: newly selected predictions. Blue: retained as predicted. Yellow: reset to random.**

`next_input = where(new_mask, sampled_prediction, original_random_map)`

<small>Original Figure 4, Han et al., GRN v2, CC BY 4.0. Illustrative stages and ratios, not the released 50-round schedule. Original repeats “Step #3” above the 75% column. [Source](https://arxiv.org/html/2604.13030v2#S3.F4).</small>

---

## 05 · HBQ expresses a quantized feature as a binary path

![width:1120](grn_presentation_assets/paper_fig2_hbq.png)

Higher bits carry coarser information. Lower bits add precision.

<small>Original Figure 2, Han et al., GRN v2, CC BY 4.0. Binary partition of each feature scalar. This precision hierarchy is distinct from generation rounds. [Source](https://arxiv.org/html/2604.13030v2#S3.F2). Worked example in notes §05.</small>

---

## 06 · Bits change prediction factorization

![height:420](grn_presentation_assets/06_heads.png)

Binary visual labels still use floating-point transformer computation.

<small>Four precision bits do not require four sequential transformer calls. Local sampler and HBQ code.</small>

---

## 07 · GRN and dense DiT share the main compute scaling

![height:365](grn_presentation_assets/07_complexity.png)

$$O\left(KL\left(Nd^2+N^2d\right)\right)$$

<small>K evaluations, L layers, N attended tokens, d width. Schematic scaling, fixed remaining dimensions. [DiT](https://arxiv.org/abs/2212.09748) and local GRN attention.</small>

---

## 08 · GRN proposes adapting rounds per whole image

![height:410](grn_presentation_assets/08_adaptive.png)

**Potential saving requires a validated schedule and actual early termination.**

<small>Illustrative budgets, not measurements. Current local T2I/T2V adapter uses the released fixed curve. [GRN §3.2](https://arxiv.org/html/2604.13030v2#S3.SS2).</small>

---

## 08b · Diffusion can adapt computation too

![height:395](grn_presentation_assets/08b_adaptive_comparison.png)

**Adaptive computation is not exclusive to GRN.**

<small>TeaCache is integrated for supported vLLM-Omni pipelines, e.g. Qwen-Image; Cache-DiT provides additional reuse strategies. This is not entropy-based round selection or per-region skipping. [TeaCache](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/teacache/) · [Cache-DiT](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/).</small>

---

## 09 · Reported GRN latency lies between SDXL and FLUX-dev

![height:380](grn_presentation_assets/09_latency.png)

GRN takes **30% less time than FLUX-dev**, **2.31× SDXL’s time**, and **2.76× SD3 Medium’s time**.

<small>Authors’ reported sampling latency, one H100, 1024², model-specific settings. This is not a quality-matched rerun or our vLLM-Omni benchmark. [FasterGRN Table 1](https://arxiv.org/html/2611.33982v1#S4).</small>

---

## 09b · The faster and higher-adherence models differ

![height:420](grn_presentation_assets/09b_tradeoff.png)

<small>Same study and configurations as slide 09. GenEval axis shows 0.50–0.80. It measures compositional adherence, not overall image quality. [FasterGRN Table 1](https://arxiv.org/html/2611.33982v1#S4).</small>

---

## 10 · GRN leads these selected baselines on prompt adherence

![height:410](grn_presentation_assets/10_adherence.png)

**Stronger prompt adherence supports a quality advantage in this experiment.**

<small>These scores test objects, counts, attributes and relations, not overall aesthetics. Model sizes, training data and settings differ. Results do not establish a universal quality advantage. [FasterGRN Table 1](https://arxiv.org/html/2611.33982v1#S4).</small>

---

## 11 · Inspect outputs as well as benchmark scores

![height:395](grn_presentation_assets/local_grn_sample.png)

Prompt correctness? Artifacts? Detail? Diversity across seeds?

<small>Local GRN 2B, 1024², 50 rounds, seed 42. One selected image cannot establish superiority. For video, authors report occasional missing details and distortions. [GRN limitations](https://arxiv.org/html/2604.13030v2#S6). Notes §11 gives the prompt.</small>

---

## 12 · vLLM-Omni can host GRN’s three logical operations

![height:400](grn_presentation_assets/12_omni.png)

Reuse the runtime. Implement the GRN sampler and model contracts.

<small>Experimental local 2B integration. Correctness tested. Cross-model speed, physical cross-host operation and TP/SP remain unqualified.</small>

---

## 13 · Development now includes editing and acceleration

![height:420](grn_presentation_assets/13_timeline.png)

<small>Selected milestones, checked 2026-12-16. [Official GRN](https://github.com/bytedance/GRN), [RefineEdit](https://arxiv.org/abs/2609.20633), [FastGRN](https://arxiv.org/abs/2611.20021), [FasterGRN](https://arxiv.org/abs/2611.33982).</small>

---

## 14 · FastGRN and FasterGRN take different routes

![height:410](grn_presentation_assets/14_followups.png)

**Their step counts and speedups belong to different experiments.**

<small>Independent preprints, not features of our adapter. [FastGRN](https://arxiv.org/html/2611.20021v1) / [FasterGRN](https://arxiv.org/html/2611.33982v1). Near-teacher quality means particular measured metrics, not identical outputs.</small>

---

## 15 · GRN offers a different refinement design

![height:420](grn_presentation_assets/15_takeaways.png)

**Evaluate speed together with quality and implementation maturity.**

<small>Questions and discussion</small>

---

## 16 · Discussion: separate quantization from refinement

![height:365](grn_presentation_assets/16_discussion.png)

**HBQ: uniform scalar quantization + binary encoding.**
**Global refinement does not fundamentally require HBQ.**

<small>Equivalence assumes the same bounded input, precision, bin centers and tie rules. GRN studies bit and bin-index prediction; other representations require adaptation/retraining. Quantizer equivalence does not imply identical trained systems. [HBQ §3.1](https://arxiv.org/html/2604.13030v2#S3.SS1) · [Prediction variants §4.5.1](https://arxiv.org/html/2604.13030v2#S4.SS5.SSS1).</small>

---

## 16b · Discussion: image latent representations

| Model / approach | Image latent representation |
|---|---|
| Stable Diffusion / SDXL | Continuous VAE features |
| FLUX.1 | Continuous autoencoder features |
| VQ-Diffusion | Discrete indices into a learned vector codebook |
| GRN | HBQ bits encoding uniformly quantized scalar features |

**HBQ is a simple, competitive alternative to learned VQ—not a universally superior quantizer.**

<small>HBQ quantizes scalars independently; learned VQ quantizes vectors jointly. Compare reconstruction at matched bitrate and comparable training/model capacity. Weight quantization (e.g. INT8/FP8) is a separate topic. [SDXL](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_xl) · [FLUX.1](https://huggingface.co/docs/diffusers/api/pipelines/flux) · [VQ-Diffusion](https://arxiv.org/abs/2111.14822) · [GRN](https://arxiv.org/html/2604.13030v2#S3.SS1).</small>

---

## Appendix A · What a controlled serving comparison needs

![height:420](grn_presentation_assets/16_benchmark.png)

<small>Prepared local study: GRN / SD3.5 Medium / SDXL, one full worker, 1024², 50 rounds/steps. No verified outcome retrieved. Last access check: 2026-12-07.</small>

---

## Appendix B · The two equations behind the discrete representation

**HBQ reconstruction**

$$\hat{x}=\sum_{j=1}^{M}(2b_j-1)2^{-j}$$

**Binary predictive entropy**

$$h(p)=-p\log_2p-(1-p)\log_2(1-p)$$

`p = 0.99 → h ≈ 0.081`  `p = 0.50 → h = 1`

<small>Confidence is a signal to calibrate. It is not a guarantee of image quality. Local HBQ and C2I code.</small>

---

## Appendix C · The original paper reports a separate timing result

![height:420](grn_presentation_assets/18_original_speed.png)

<small>1024² T2I. Authors report the same devices, with bare eager GRN versus optimized Diffusers baselines. Exact GPU and complete per-model settings are not specified in §4.5.4. Do not combine these times with slide 09. [Original GRN paper](https://arxiv.org/html/2604.13030v2#S4.SS5.SSS4).</small>

---

## Appendix D · Acceleration changes quality metrics differently

![height:420](grn_presentation_assets/10_quality.png)

**A quality–latency trade-off needs more than one score.**

<small>Different units and datasets. Prompt adherence slightly decreases while COCO FID improves in the authors’ paired experiment. [FasterGRN Tables 1–2](https://arxiv.org/html/2611.33982v1#S4).</small>
