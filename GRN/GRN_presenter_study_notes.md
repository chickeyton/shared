# Presenter study notes: GRN and continuous diffusion

Prepared 2026-12-16, Asia/Shanghai. Audience assumption: engineers familiar with
neural networks, with mixed familiarity with image generation. These notes map
to the 21 core slides (including 01b, 04b, 08b, 09b and 16b) and four appendices in
[the presentation](GRN_presentation.md).

Quality and performance comparisons updated 2026-12-18 using the previously verified paper tables.

## How to use the two files

Open the presentation in a Markdown viewer. The PNG diagrams render without
Mermaid support. Marp-compatible front matter and `---` slide separators also
allow a Marp viewer to present it as a 16:9 deck. Keep the accompanying
`grn_presentation_assets` folder beside the presentation. The ordinary Markdown
view is a scrollable presentation. Marp interprets the image-height hints.

Read these notes privately. Each section gives the explanation to supply aloud,
the likely misunderstanding, and the source or evidence boundary. Rehearse with
the figures, not by reading the notes verbatim.

| Route | Slides | Suggested allocation |
|---|---|---|
| 15 minutes | 01–05, 07–10, 12–16, skip 04 and 09b | 7 min mechanism using original Figure 4 on 04b, 4 min speed/quality evidence, 2 min integration/developments, 2 min discussion including 16 |
| 25 minutes | All 21 core slides | 11 min background/mechanism, 7 min speed/quality, 4 min integration/developments, 3 min discussion including 16 and 16b |
| 30 minutes | Core slides plus selected appendices | 12 min mechanism, 8 min evidence, 5 min integration/developments, 5 min discussion |

For 15 minutes, explain the bit-versus-index distinction while showing slide 05.
Skip the single generated example and keep the chronology to 30 seconds. For
30 minutes, use Appendix A to discuss fair benchmarks and Appendix B to answer
questions about entropy. Appendix C is optional context, not a second speed
ranking to merge with slide 09.

## Opening script

“GRN changes the representation and update rule used to generate an image. It
predicts discrete visual labels and repeatedly refines the whole image. I will
compare that loop with continuous diffusion, then examine the evidence for speed
and output quality. Finally, I will show what it took to integrate the released
model into vLLM-Omni and where recent research is taking the design.”

Keep three evidence categories distinct throughout:

| Category | What you may say |
|---|---|
| Local code observation | “This pinned implementation executes this operation.” |
| Authors’ experiment | “This paper reports this result under its protocol.” |
| Our integration test | “Our adapter reproduces the pinned reference on the tested cases.” |

Neither a code inspection nor a reference-parity test proves better perceptual
quality or lower serving latency than a different model.

## 01 · Cover: establish the comparison

**Say:** “The upper row represents a continuous visual state. The lower row
represents discrete visual codes. Both still feed large neural networks.”

The cover values are illustrative. They are not a real intermediate image or a
measured generation trajectory. Explain that “diffusion” here includes common
continuous latent diffusion and flow-matching models for practical comparison.
Mathematical diffusion, flow matching and discrete-state models are related but
not identical categories. Avoid spending the opening on taxonomy.

**Transition:** “Most of the overall pipeline is familiar. The repeated update
is where we should look.”

## 01b · Background: the paper and the problem it addresses

Full title: **Generative Refinement Networks for Visual Synthesis**.
Organization and year: **ByteDance, 2026**.
Authors: **Jian Han, Jinlai Liu, Jiahuan Wang, Bingyue Peng and Zehuan Yuan**.
The original arXiv submission was April 14, 2026; the v2 studied here was
revised July 7, 2026. “GRN” refers to Generative Refinement Network(s).
The official repository is maintained under ByteDance's GitHub organization.

**Say:** “This is a 2026 visual-generation paper. Its motivation combines
three problems: loss of detail in discrete tokenization, errors that cannot be
revised after a token is committed, and fixed sampling budgets that spend the
same number of rounds on easy and hard samples.”

Walk through the three arrows in the diagram:

- **HBQ:** progressively finer binary quantization reduces the quantization
  error of the bounded latent feature. This does not make the complete image
  autoencoder lossless; learned compression and finite precision remain.
- **Global refinement:** subsequent rounds can revise previous predictions,
  allowing error correction. Do not imply diffusion lacks iterative correction;
  the motivation concerns irrevocable commitments in conventional AR schemes.
- **Entropy-guided budgeting:** categorical predictions expose a confidence
  signal for assigning different round budgets to whole samples. This is a
  proposed adaptive policy, not automatic compute savings in our fixed-round
  T2I adapter and not a capability exclusive to discrete generation.

These are the authors' motivations, not a proof that every diffusion model
uses fixed computation or that all discrete tokenizers have poor reconstruction.
Later slides separate the proposed mechanism, released implementation and
measured evidence. Allow 45–60 seconds here, including in the 15-minute route.

Verified December 18, 2026 against the [original arXiv record](https://arxiv.org/abs/2604.13030),
[v2 paper](https://arxiv.org/html/2604.13030v2) and
[official source repository](https://github.com/bytedance/GRN).

## 02 · Pipeline: separate conditioning, generation and decoding

Text encoding produces conditioning embeddings. An iterative backbone updates a
compressed visual representation. A visual decoder turns its final features
into pixels. UMT5 performs the first role in the GRN pipeline. It is a language
encoder, not a next-token image generator.

This architecture explains why GRN can use a framework module called
“diffusion” even though its sampler differs. The runtime can host iterative
image generation without requiring every model to use a continuous solver.

**Point at:** the middle boxes. “Most generation work happens here. The input
state, prediction target and update equation differ.”

Source: [Diffusers schedulers](https://huggingface.co/docs/diffusers/api/schedulers/overview),
[our GRN wrapper](D:/repo/GRN/vllm_omni_grn/vllm_omni/diffusion/models/grn/pipeline_grn.py).

## 03 · Continuous diffusion: the network and scheduler have different jobs

For a typical text-to-image request, initialize a Gaussian latent, condition the
network on the current latent and timestep/noise level, and obtain a continuous
prediction. Depending on the formulation, that prediction can represent noise,
velocity or a clean sample. A compatible scheduler turns it into the next state.
Repeat, then decode.

**Say:** “The network estimates a useful direction or target. The scheduler
decides how to move the sample.”

During typical continuous training, construct a noisy/interpolated latent at
a sampled noise level and regress the chosen continuous target, commonly with
a squared-error objective. The target convention and inference scheduler must
agree. This distinguishes the learning target from the inference state update.

The diagram hides solver details intentionally. Different solvers may require
different numbers of evaluations. A UI step count is therefore not always an
accurate measure of network work. Classifier-free guidance also changes cost.

Do not say continuous diffusion cannot revise an earlier region. Its latent
state changes throughout generation. Do not say diffusion inherently requires
a fixed number of steps. Adaptive methods and distilled few-step models exist.

## 04 · GRN: predict a full map, then prepare the next input

Let `R` be the initial random label map, `Y_t` a sampled prediction and `S_t` a
binary selection mask. The next input is:

```text
F_(t+1) = where(S_(t+1), Y_(t+1), R)
```

The same original `R` supplies the random entries across rounds. A new selection
mask chooses which predictions survive into the next input. The mask is not a
list of permanently completed pixels. Any label can change again.

The transformer consumes the whole visual grid and produces categorical logits
for all output labels. CFG combines conditional and unconditional logits.
Temperature changes the sampling distribution. The final decoder receives
features reconstructed from the last prediction, rather than the noisy mixed
map prepared for a hypothetical next round.

During GRN training, mix ground-truth visual labels with random labels at a
sampled mixing ratio. Train the network to recover the clean labels using
cross-entropy. At inference, predictions take the place of the unavailable
ground truth in the evolving input map. Both approaches learn from corrupted
representations, but their targets and update rules differ.

**Walk the arrows:** current map, model prediction, sampling/mixing, next map.
Then contrast the bottom operation with the scheduler on slide 03.

**Important detail:** do not describe this as selecting only the highest-confidence
positions. The pinned original method selects positions randomly at the chosen
mixing ratio. The project webpage simplifies this wording. Use the source code
for this mechanism. Later acceleration methods deliberately change the rule.

Sources: [request-local sampler](D:/repo/GRN/vllm_omni_grn/vllm_omni/diffusion/models/grn/sampler.py),
[upstream inference](D:/repo/GRN/GRN/grn/models/grn.py).

## 04b · Walk through the original paper's update figure

The figure is the authors' original Figure 4. The downloaded SVG is retained,
and the presentation embeds a PNG rendering without changing the artwork.
Attribute it to Jian Han, Jinlai Liu, Jiahuan Wang, Bingyue Peng and Zehuan Yuan,
*Generative Refinement Networks for Visual Synthesis*, arXiv:2604.13030v2,
Figure 4, under CC BY 4.0.

**Point from left to right:** “Start with the random label map. At the next
illustrated stage, the mask chooses some sampled predictions. Later, some new
locations take predictions, some remain selected, and some return to their
original random values.”

Explain the legend before discussing percentages:

- Gray `R`: the position currently takes its original random label.
- Pink `F`: the position newly takes a sampled prediction.
- Blue `F`: it remains selected as predicted rather than random. This does not
  imply the bit's numerical value is frozen. The network predicts the whole map.
- Yellow `R`: a previously selected position returns to its original random label.

The diagram uses symbolic grid cells. It does not show a literal RGB image,
the exact 64-channel layout, or the actual sampled bit values. The retained
prediction fraction can grow even while individual positions reset to random.
The five illustrated stages and 25% increments are explanatory, not the pinned
T2I schedule. The original image labels both the 50% and 75% columns “Step #3”.
Keep that source typo intact and refer to the 75% column as the next stage.

`sample_bits()` in our earlier explanation means drawing from the predicted
categorical probabilities, implemented with `torch.multinomial`. It produces
the predicted map. Drawing the mask that mixes predictions with the original
random map is a separate operation.

Source: [Figure 4 and §3.2](https://arxiv.org/html/2604.13030v2#S3.F4).

## 05 · HBQ: explain the tree with a number

The slide now uses the authors' original Figure 2, attributed to the same
authors and paper under CC BY 4.0. It shows the scalar partition tree, rather
than a sequence of transformer generation rounds. The visual encoder bounds features with `tanh`. HBQ compares each scalar with
successively refined centers. Each comparison chooses a lower or upper half.
With two bits, the reconstruction centers are −0.75, −0.25, +0.25 and +0.75.

Use `x=0.30`: the first comparison chooses the positive half. The second chooses
its lower half, producing `10`, reconstructed as `0.25`. Explain that this is a
teaching example, not the released four-bit precision setting.

For M bits, all bit strings and bin indices have a one-to-one mapping. The
quantizer is a uniform dyadic scalar quantizer, with a particular tie convention.
The levels sit inside [-1,1], not on both endpoints. At an exact boundary, the
code's `>` comparison sends a tie to the lower branch.

The reconstruction formula is in Appendix B. Its first term contributes ±1/2,
the next ±1/4 and so on. This explains coarse-to-fine numerical significance.
It does not mean that the generator must produce each bit sequentially.

HBQ quantizes image/video features. It is separate from INT8/INT4 weight
quantization, and does not turn transformer matrix multiplications into binary
operations. Finite-bit scalar quantization has finite error. Neither the whole
tokenizer nor its generated images are mathematically lossless.

Source: [HBQ utilities](D:/repo/GRN/GRN/grn/utils_t2iv/hbq_util_t2iv.py).

### Optional paper picture: HBQ reconstruction at increasing precision

![Original GRN Figure 3: reconstructions with increasing HBQ precision](grn_presentation_assets/paper_fig3_hbq_examples.png)

Original Figure 3, Han et al., GRN v2, CC BY 4.0, reproduced unchanged.
These examples use increasing portions of the HBQ precision representation.
They do not show successive GRN generation rounds. Use them to answer why
higher/lower bits carry different amounts of reconstruction detail.
Source: [Figure 3](https://arxiv.org/html/2604.13030v2#S3.F3).

## 06 · Bit prediction: the information is equivalent, the model differs

For one channel at four-bit precision, an index head chooses among 16 bins.
A bit head emits four binary distributions. That is 16 logits versus 8 logits
per channel. In the released 64-channel configuration, the totals are 1,024
versus 512 logits per visual position.

The binary heads share the transformer context. “Factorized output” does not
mean the model ignores all visual relationships. It means the output layer
represents separate conditional categorical distributions at that round.
Refinement lets later predictions depend on the current full map.

The position count remains the number of spatial/temporal visual positions.
Do not multiply the attention sequence length by 256 merely because a position
has 256 output labels. Those labels occupy feature/output channels.

**Likely question:** “Is this just a fancy bin index?”

**Answer:** “For storing the scalar value, the information is equivalent. For
learning and sampling, the prediction factorization differs. Neither choice
by itself guarantees a speed or quality advantage.”

## 07 · Complexity: identify which variable an optimization reduces

For a standard dense transformer with fixed expansion ratios, a simplified
backbone cost is `O(K L (N d² + N² d))`. Projections and feed-forward layers
contribute the first term. Full attention contributes the second. Text tokens
and guidance branches add costs omitted by this schematic expression.

For fixed L, N and d, halving evaluations K roughly halves backbone arithmetic.
For fixed other dimensions, quadrupling visual tokens raises the attention term
16-fold. Doubling image width and height gives approximately four times as many
tokens at fixed effective compression/patch size. Longer video also raises N.

These plots are algebraic illustrations, not hardware benchmark predictions.
Flash/efficient attention can change memory behavior without eliminating all
quadratic attention arithmetic. U-Net-based diffusion has a different cost
structure and is not covered by the DiT expression.

Our GRN path builds a dense block-diagonal attention mask. Its mask storage is
an implementation issue worth optimizing. Upstream has sequence-parallel hooks,
but our current adapter has not qualified GRN TP/SP. Independent replicas improve
throughput but do not reduce one request's memory requirement. Rounds remain
sequential because each needs the prior state.

Sources: [DiT](https://arxiv.org/abs/2212.09748),
[GRN attention](D:/repo/GRN/GRN/grn/models/basic.py).

## 08 · Adaptive rounds: distinguish a confidence signal from a quality oracle

For binary probability p, entropy is near zero when the model strongly prefers
one bit and maximal at p=0.5. A scalar summary can guide a budget, but the model
can be confidently wrong. A global mean can hide uncertainty in a small region.

The original paper describes choosing a budget after warm-up. This is different
from continually judging final image quality. Advancing the progress/mixing
schedule appropriately matters as much as reducing the loop count.

The figure's 20, 35 and 50 rounds are hypothetical. Their sum is 105, compared
with 150 for three fixed 50-round requests. That is 30% fewer sample-rounds and
an ideal backbone-work ratio of 150/105=1.43. It is not a measured 1.43× latency
improvement. Text encoding, decoding and policy overhead remain.

With batch size one, an actual early return lets the worker accept the next
request. With batching, remove or replace completed requests. Continuing to
evaluate a frozen completed sample still spends backbone compute. The pinned
C2I code freezes state inside a full outer loop. The pinned T2I/T2V adapter uses
its released fixed curve and does not currently use entropy for request budgets.

Sources: [C2I loop](D:/repo/GRN/GRN/grn/utils_c2i/denoiser.py),
[fixed schedule](D:/repo/GRN/vllm_omni_grn/vllm_omni/diffusion/models/grn/schedule.py),
[public discussion of released-path adaptivity](https://github.com/bytedance/GRN/issues/6).

## 08b · Adaptive diffusion computation already exists in vLLM-Omni

**Say:** “GRN exposes categorical probabilities, making entropy readily
available. Diffusion can adapt its computation too, using other signals.
vLLM-Omni already supports adaptive caching; that differs from choosing fewer rounds.”

Original GRN averages entropy across an entire sample after warm-up. It does
not assign separate refinement budgets to a sky region and a face region.
Confidence means certainty about a prediction, not how much quality the user
requires, and high confidence can still be wrong.

The C2I implementation computes remaining rounds as
`round(clip(k * H + b, Tmin - warmup, Tmax - warmup))` and adds warm-up
to obtain the total budget. The paper's example uses warm-up 5, Tmin 20,
Tmax 50, k=700 and b=-620. These are calibrated settings, not universal
constants. The released outer loop still evaluates completed samples; freezing
their states alone does not realize the corresponding compute savings.

Ordinary continuous diffusion outputs noise, velocity or clean-latent estimates,
so GRN's categorical entropy formula cannot be applied directly. Alternatives
include learned sample-specific step selection, as in AdaDiff, or numerical
solvers that adjust step sizes using integration-error estimates. A shorter
sampling trajectory must still reach the denoised endpoint; stopping midway
can leave noise. Numerical integration error is not a perceptual-quality oracle.

In vLLM-Omni, TeaCache estimates changes between timestep-modulated inputs,
accumulates a calibrated change measure and compares it with a threshold.
Below the threshold, it reuses a cached transformer residual; otherwise, it
recomputes and refreshes the cache. The scheduler still advances through its
timesteps. This can reduce expensive network computation without reducing the
configured timestep count. Decisions concern transformer reuse, not independent
budgets for image regions. Cache-DiT offers additional caching strategies.

The official TeaCache guide demonstrates Qwen-Image with
`cache_backend="tea_cache"`. Support and calibration depend on the pipeline;
this does not establish cache support for our GRN adapter. More aggressive
reuse can change outputs and degrade quality. Benchmark latency and adherence
together rather than quoting a universal cache speedup.

Checked December 18, 2026: the inspected local diffusion code and official
documentation show these cache backends. We did not find an integrated
GRN-style entropy budget or AdaDiff-style automatic per-prompt step selector
in that inspection; this is not an exhaustive claim about every upstream branch.

For the short talk, spend about 45 seconds on this slide: “GRN adjusts how many
rounds; TeaCache adjusts how much gets recomputed within the rounds.”

Sources: [vLLM-Omni TeaCache guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/teacache/),
[Cache-DiT guide](https://docs.vllm.ai/projects/vllm-omni/en/latest/user_guide/diffusion/cache_acceleration/cache_dit/),
[AdaDiff: Adaptive Step Selection](https://arxiv.org/abs/2311.14768),
[adaptive SDE sampling](https://arxiv.org/abs/2105.14080).

## 09 · Speed: read a particular experiment, not a universal ranking

The latency chart transcribes FasterGRN Table 1, using one H100 and 1024²
for the displayed models. These are the authors' configurations, not our run.

The slide now makes the relative latency explicit. From the published times:

| Comparison | Calculation | Interpretation under this protocol |
|---|---|---|
| GRN versus FLUX.1-dev | 6.55 / 9.30 = 0.704 | GRN takes 29.6% less time, or a latency ratio equivalent to 1.42× in GRN's favor |
| GRN versus SDXL | 6.55 / 2.84 = 2.31 | GRN takes 2.31× as long |
| GRN versus SD3 Medium | 6.55 / 2.37 = 2.76 | GRN takes 2.76× as long |
| FasterGRN versus GRN | 6.55 / 3.23 = 2.03 | The accelerated variant reduces sampling time relative to its own baseline |

“30% less time” and “1.42×” use different denominators. They describe the same
latency comparison, not a 42% latency reduction. These are arithmetic results
from reported sampling times, not measured serving throughput or cost savings.

**Say:** “This study contains both diffusion models faster than baseline GRN
and a larger flow model slower than it. Read latency together with quality.”

The authors report GenEval 0.72 for GRN, 0.55 for SDXL, 0.62 for SD3 Medium and
0.67 for FLUX.1-dev. Training data, architecture and settings differ. Core
generator parameter counts also exclude substantial text-encoder costs.

Sampling latency is not automatically end-to-end API latency or sustained
serving throughput. Do not assume text encoding or image encoding is included
unless the protocol establishes that boundary. Do not call SD3 Medium SD3.5
Medium. Our pending benchmark selected SD3.5 Medium, a different checkpoint.

Source: [FasterGRN §4.1 and Table 1](https://arxiv.org/html/2611.33982v1#S4).

## 09b · Use the speed–adherence plot to explain the trade-off

Read left as lower sampling latency and up as higher GenEval. The vertical axis
is deliberately labeled 0.50–0.80 rather than a full 0–1 range. Compare the
numeric score changes, not the apparent area or separation of the dots.

GRN lies above FLUX-dev and to its left in this study, but SDXL and SD3 Medium
are farther left with lower adherence scores. This is a comparison of the
reported operating points. It does not establish a Pareto frontier over every
possible model, solver, checkpoint or quality metric.

## 10 · Quality: compare adherence, then discuss other dimensions

The main quality slide compares GRN with three continuous diffusion/flow
baselines from the same study as the latency slide. Both panels highlight
prompt adherence, using GenEval and DPG-Bench rather than an overall aesthetic
score. The paired GRN/FasterGRN acceleration metrics remain in Appendix D.

| Model | GenEval, higher is better | DPG-Bench, higher is better |
|---|---:|---:|
| GRN 2B | 0.72 | 85.64 |
| FLUX.1-dev | 0.67 | 84.00 |
| SD3 Medium | 0.62 | 84.10 |
| SDXL | 0.55 | 74.70 |

**Say:** “GRN demonstrates a quality advantage over these selected baselines
in following compositional prompts under this study's configurations. This is
evidence for better adherence, rather than proof that every GRN image looks
more realistic or attractive.”

Point to the adherence ranking, then compare it with the latency ranking.
The models differ in architecture, training data, parameter count and sampling
settings. The experiment does not isolate discrete generation as the cause.

Two mechanism claims need care. HBQ preserves visual information, but tokenizer
reconstruction and generation are separate tests. Global refinement allows
correction, but continuous diffusion also revises its visual state during
generation. Neither mechanism alone guarantees superior output quality.

For video, acknowledge the original authors' reported weaknesses: some generated
clips lack rich detail or show distortions. Do not generalize an image-adherence
score to temporal consistency or video quality. Source:
[original GRN limitations](https://arxiv.org/html/2604.13030v2#S6).

The paired GRN/FasterGRN figures come from the same follow-up study. Read the
exact scores directly from the figure. The direction arrows matter: adherence scores favor larger
values, while FID favors smaller values.

**Say:** “The accelerated method improves one distribution metric while
slightly reducing the adherence metrics. Similar overall quality is not the
same as identical images or unchanged performance on every criterion.”

GenEval asks whether requested objects, counts, colors and relations appear.
DPG-Bench checks more detailed semantic constraints. FID compares distributions
of image features and does not directly score whether each image follows its
prompt. A tokenizer's reconstruction metric instead tests encode/decode of
existing images. A good reconstruction score alone does not prove good generation.

Do not combine the original GRN paper's prompt-rewritten GenEval score of 0.76
with these follow-up scores as if they measure progress under one protocol.
This deck deliberately uses a single follow-up study for the main speed/quality
comparison. Similarly, compare FID only with the same reference set and protocol.

Sources: [FasterGRN Tables 1–2](https://arxiv.org/html/2611.33982v1#S4),
[original GRN Table 4 and rewriting note](https://arxiv.org/html/2604.13030v2#S4.SS3).

## 11 · Example output: guide the audience's inspection

Prompt: “A cute orange cat playing in a green garden, natural daylight,
photograph.” This is the actual local 1024² GRN 2B result at 50 rounds,
guidance 3.0, temperature 1.1 and seed 42. It is a selected example, not a
representative quality study or a comparison with a diffusion-generated image.

Ask the audience to distinguish prompt adherence from aesthetic preference.
Look for object identity, action and setting, then inspect anatomy, boundaries
and textures. To judge diversity, inspect several seeds. For T2V, add motion
consistency, flicker, identity preservation and action completion.

![Quality dimensions](grn_presentation_assets/11_quality_axes.png)

The diagram above is a teaching framework, not a measured composite score.

Source: [saved local image](grn_presentation_assets/local_grn_sample.png),
[reference image hash and engine check](D:/repo/GRN/grn_validation/engine_result.json).

## 12 · Integration: moderate model work, smaller architectural changes

The three logical operations can share one worker or occupy two or three
component workers. The role name `denoise` is a framework convention. GRN's
actual middle operation is categorical refinement. MP4 encoding follows model
execution and is not a fourth model stage.

The integration reused worker execution, registry/topology resolution, stage
pools, shared-memory/NIXL connectors and output services. The custom work covers
explicit checkpoint loading, the sampler, request-local RNG, payload contracts,
and image/video output semantics. A shared optional model-owned video validation
hook checks requests before allocating asynchronous jobs.

The difficult correctness boundaries were schedule preservation, seed handling,
temporal reshaping, decoder cache cleanup and typed media. T2V required a
normalized-float bridge that preserves upstream byte quantization while letting
the existing runner own transport preparation. Default shared-server video
storage was unwritable, so tests used a workspace-owned directory.

Saved evidence records eight T2I reference cases, six T2V EGD frame-hash cases,
native video latent/frame equality, API/replica checks and 631 CPU tests. These
establish compatibility for tested 2B cases. They do not establish comparative
speed, the 8B architecture, single-clip TP/SP or production-scale throughput.
The two-CLI TCP test used one physical host. No Ray backend was added.

**Likely question:** “Does the model fit the existing architecture?”

**Answer:** “Yes for full-forward and component-stage execution. Parallelizing
one refinement transformer across GPUs needs additional model/runtime work.”

Sources: [T2I ledger](D:/repo/GRN/GRN_distributed_integration_issues.md),
[T2V design](D:/repo/GRN/GRN_T2V_design.md),
[saved tests](D:/repo/GRN/grn_validation/t2v_results/README.md).

## 13 · Recent development: keep release tracks separate

The official README lists the April 14 release and June 26 unified 8B
announcement. The latter covers T2I/T2V/I2V according to the authors. It is
broader than our tested task-specific 2B integration.

Independent work includes RefineEdit, first submitted September 17 with a
September 25 revision, which studies training-free editing through bit routing
and stabilization. FastGRN and FasterGRN appeared November 15 and November 25.
These are distinct research projects. Do not present them as a single official
ByteDance software release or as implemented features of our adapter.

This is a selected timeline checked on December 16, not a claim that no other
work exists. Searches also surfaced SparseGRN through secondary indexes. It is
excluded from the talk because its current primary record/status was not
verified here. No performance result from that secondary listing is used.

Sources: [official README](https://github.com/bytedance/GRN),
[RefineEdit primary record](https://arxiv.org/abs/2609.20633),
[FastGRN record](https://arxiv.org/abs/2611.20021),
[FasterGRN record](https://arxiv.org/abs/2611.33982).

## 14 · Follow-ups: two different acceleration strategies

FastGRN trains a few-step student. Its reported four-step T2I student approaches
its teacher's GenEval at 256². Do not extrapolate that claim to native 1024²
quality, or interpret fewer steps as an equal end-to-end latency ratio.

FasterGRN keeps weights frozen and changes inference through schedule advancement,
stable-token reuse and guidance control. Its H100 study reports 2.03× sampling
speedup over its own GRN baseline. Freezing/reuse changes the original algorithm.
It does not prove an exact append-only KV cache exists for unmodified GRN.

**Explain the engineering distinction:** a trained student needs a new
checkpoint and a compatible sampler. A training-free acceleration still needs
new state management and quality qualification. Neither is simply changing the
original request's `num_inference_steps` field.

The two papers use different resolutions, teachers, hardware and timing scopes.
Do not multiply their speedup claims. Changes that preserve one metric can still
alter diversity, detail or prompt adherence. Both methods require an integration
and validation plan separate from the faithful baseline.

Sources: [FastGRN Table 3 / Figure 5](https://arxiv.org/html/2611.20021v1#S5),
[FasterGRN method and Table 1](https://arxiv.org/html/2611.33982v1#S3).

## 15 · Closing script

“GRN changes how we represent and update the image. Its dense transformer still
has familiar scaling costs. The opportunity is reducing useful generation work
while preserving the quality we care about. Published results are promising,
but each belongs to its own protocol. Our integration establishes a correctness
baseline that can support the next controlled performance and quality study.”

Invite the audience to choose the next engineering question: faithful serving,
entropy-based schedule adaptation, token reuse or a distilled checkpoint.

## 16 · Discussion: what HBQ contributes, and what refinement requires

**Say:** “At fixed precision, HBQ is equivalent to uniform scalar quantization
with ordered binary encoding. The hierarchy describes the significance of the
bits; it does not produce a fundamentally different quantization grid. The
representation and the refinement algorithm are separate design choices.”

For a scalar bounded to [-1,1], M HBQ bits reconstruct
`sum((2*b[j]-1) * 2**(-j), j=1..M)`. If k is the integer encoded by
those bits, this is `-1 + (2*k+1)/2**M`: precisely the centers of 2**M
equal-width bins. For M=4, x=0.30 maps to bin 10, bits 1010, and 0.3125.
An ordinary uniform quantizer with the same centers and tie rules produces the
same result. In HBQ's strict-greater-than test, exact internal boundaries go to
the lower bin. Endpoint-inclusive grids or other rounding rules can differ.

This equivalence concerns the forward quantization and representation. It does
not establish identical training behavior for arbitrary implementations:
straight-through gradients, losses, initialization and encoder/decoder training
must also match. Nor is this an equivalence to every learned vector quantizer.
HBQ avoids a learned codebook, but ordinary scalar quantization can do so too.

The bit representation permits M binary heads (2M logits) instead of one
2**M-way index head. That benefit also exists with ordinary uniform
quantization followed by binary encoding; it is not exclusive to the recursive
HBQ procedure. Baseline GRN uses the same selection probability for all bit
significances; the hierarchy does not imply preferential randomization of less
significant bits.

The global refinement rule needs predictable labels, a random initial map and
a repeated prediction/mixing process. It does not mathematically require HBQ.
The paper's GRN_bit and GRN_ind experiments demonstrate bit versus bin-index
prediction within the HBQ representation. They do not by themselves validate
every alternative tokenizer. Using learned VQ indices or another discrete
representation is a possible adaptation that generally needs retraining and
quality evaluation, rather than a checkpoint-compatible substitution.

Separate the evidence: the paper demonstrates a trained tokenizer and generator
that work well together. Those system results do not establish that the HBQ
quantization rule outperforms an equivalent uniform quantizer. Global refinement
is the central generation mechanism being explained in this talk; the tokenizer,
training and adaptive scheduling are additional parts of the proposed system.

Discussion question: “If we keep the quantized labels identical, what changes
when we replace recursive HBQ with uniform quantization plus binary encoding?”
Answer: nothing in the forward representation, provided the stated conventions
match. To study refinement's effect, keep the representation fixed and vary the
update rule instead.

Sources: [GRN §3.1, equations 1–3](https://arxiv.org/html/2604.13030v2#S3.SS1),
[bit versus index experiments §4.5.1](https://arxiv.org/html/2604.13030v2#S4.SS5.SSS1).
The uniform-quantizer equivalence above is an algebraic interpretation of the
paper's equations, rather than a separate empirical result reported by its authors.

## 16b · Discussion: image latent representations and HBQ versus VQ

The table distinguishes the generated image representation, not model weight
precision. Stable Diffusion/SDXL use continuous VAE latents; FLUX.1 likewise
uses continuous autoencoder latents. Their floating-point storage does not make
them discrete categorical latents in the HBQ/VQ sense. VQ-Diffusion is an
example that operates on discrete learned codebook indices. GRN predicts HBQ
labels. Therefore, neither all diffusion models nor all visual generators use
the same kind of latent representation.

**Say:** “HBQ is a simple, competitive alternative to learned VQ—not a
universally superior quantizer.”

HBQ applies fixed uniform levels to individual scalar features, with a binary
precision hierarchy and no learned codebook lookup. Learned VQ maps an entire
feature vector to a learned codebook entry. Joint vector quantization can exploit
relationships between components, whereas a learned codebook also brings storage,
assignment and training challenges. HBQ's encoder can still learn relationships
among channels; independent scalar quantization does not imply the complete
learned system ignores them.

GRN's reconstruction results support its trained HBQ tokenizer. Comparing those
results with separately trained VQ tokenizers is not a controlled proof that the
quantization rule alone is superior. To isolate that question, match bitrate,
encoder/decoder capacity, training data and training effort, and report multiple
reconstruction metrics. Generated-image quality needs a separate generator study.

INT8, FP8 or 4-bit weight quantization compresses network parameters and sometimes
activations; it does not imply that the model generates discrete image codes.
For the 15-minute route, show this table as a continuation of section 16 and
explain the continuous-versus-discrete distinction in one sentence.

Sources: [SDXL pipeline](https://huggingface.co/docs/diffusers/api/pipelines/stable_diffusion/stable_diffusion_xl),
[FLUX.1 pipeline](https://huggingface.co/docs/diffusers/api/pipelines/flux),
[VQ-Diffusion paper](https://arxiv.org/abs/2111.14822),
[GRN tokenizer and reconstruction results](https://arxiv.org/html/2604.13030v2#S3.SS1).

## Appendix A · A fair benchmark and our actual status

Fix GPU, dimensions and request workload. Record generator and encoder sizes,
weight/activation precision, CFG, attention backend, quantization, caching,
compilation, warm-up and evaluation count. Choose and report a quality target.
Include both generation-only and client-visible timing boundaries when useful.

Measure latency distribution, serial and concurrent throughput, peak allocated
tensor memory and process/device memory separately. A 200 ms NVML sample is not
the same measure as PyTorch's allocation peak. Ten samples provide a descriptive
latency snapshot, not reliable production tail estimates.

Our prepared comparison selects GRN 2B, SD3.5 Medium and SDXL, one full local
worker per model, 1024², 50 rounds/steps, two warm-ups and ten measured images.
Equal nominal steps do not ensure equal compute or quality. The first harness
attempt failed before model loading, was corrected and requeued. The last saved
access check on December 7 timed out. No verified cross-model performance result
was retrieved. This talk does not recheck the test server or infer that the
queued run succeeded. See [benchmark status](D:/repo/GRN/GRN_T2I_performance.md).

## Appendix B · Work through entropy and quantization

For HBQ bits `10`, compute `(+1)/2 + (-1)/4 = 0.25`. For four bits `1010`,
compute `0.5 - 0.25 + 0.125 - 0.0625 = 0.3125`. Changing a high bit changes
the scalar more than changing a low bit, although perceptual impact also depends
on the channel and decoder.

For p=0.5, binary entropy is one bit. For p=0.99, it is about 0.0808 bits.
This measures uncertainty in the model's distribution, not expected perceptual
error. Actual probabilities depend on whether you use conditional, guided or
temperature-scaled logits. Calibrate the policy consistently and validate it
on held-out prompts instead of tuning it on the final reported evaluation set.

## Appendix C · Explain the older timing claim without mixing experiments

The original paper's §4.5.4 reports 4 seconds average for GRN-2B, 12 for FLUX-dev
and 33 for Qwen-Image at 1024². It states the same devices and contrasts eager
GRN with optimized Diffusers baselines, but that paragraph lacks full GPU and
per-model configuration details. The H100 follow-up uses a separate protocol.

**If asked why 4 differs from 6.55:** “They come from different studies. We
cannot attribute the difference to a regression or improvement without matched
configurations and measurement boundaries.”

Do not use the older figure as our local result. Do not infer exact quality
parity or a universal advantage over all diffusion checkpoints.

## Appendix D · Quality at a faster operating point

Use the three-panel figure to explain that a faster method can preserve or
improve one evaluation while losing a little on another. Ask which quality
dimensions matter for the intended application. The explanation and source
boundaries are in §10. Avoid presenting small score changes as statistically
significant without repeated evaluations or confidence intervals.

## Questions to rehearse

| Audience question | Short answer |
|---|---|
| Is GRN just diffusion with bits? | It shares iterative whole-grid computation. Its discrete targets and resampling/mixing rule differ from the continuous solver comparison in this talk. Mathematical connections do not make their implementations interchangeable. |
| Why do some sources call GRN AR and others a third paradigm? | Terminology varies. Show the dependency across refinement rounds, full-map revisions and categorical targets instead of relying on a label. |
| Can I use an ordinary LLM KV cache? | Changing visual states invalidate ordinary exact cross-round reuse. A modified freezing/caching method needs its own quality validation. |
| Does high confidence guarantee a correct image? | No. It is a heuristic signal to calibrate, and averaging can hide localized errors. |
| Is GRN cheaper because of its binary labels? | Its backbone still uses floating-point operations. The evaluation count, visual sequence and implementation determine the main cost. |
| Why not just run the original model for four steps? | The released curve and factorized predictions need appropriate trajectories. A distilled four-step student has different trained weights. |
| Is the 8B announcement supported in our adapter? | Our saved qualification is for task-specific 2B checkpoints. The larger unified model needs explicit architecture/loading and parity work. |
| Are three stages necessary? | There are three logical operations, but one worker can execute all of them. Splitting is a placement choice. |
| Does lower FID guarantee better text rendering? | No. Prompt adherence, text rendering, aesthetics and distribution similarity require different evaluations. |
| Which model should we serve? | Choose the workload and quality target, then compare qualified implementations on the same hardware. This talk does not establish a universal winner. |

## Source map and attribution

Figures 2 and 4 in the deck, and Figure 3 in these notes, reproduce the original
GRN paper's artwork with attribution under CC BY 4.0. Other diagrams are newly
drawn teaching illustrations. Numeric charts transcribe
the cited tables and retain their units. They do not reproduce a matched local
benchmark. The image on slide 11 comes from our actual saved GRN run.

| ID | Primary source | Used for |
|---|---|---|
| S1 | [Original GRN paper v2](https://arxiv.org/html/2604.13030v2) | Terminology, original adaptive proposal and historical speed claim |
| S2 | [Official GRN repository](https://github.com/bytedance/GRN) | Official announcements and task scope |
| S3 | [FasterGRN v1](https://arxiv.org/html/2611.33982v1) | H100 latency, paired quality and inference-only acceleration |
| S4 | [FastGRN v1](https://arxiv.org/html/2611.20021v1) | Trained few-step student at the reported evaluation resolution |
| S5 | [RefineEdit v4](https://arxiv.org/abs/2609.20633v4) | Editing follow-up and submission/revision dates |
| S6 | [GRN issue 6](https://github.com/bytedance/GRN/issues/6) | Public discussion of released-path adaptive scheduling |
| S7 | [Diffusers schedulers](https://huggingface.co/docs/diffusers/api/schedulers/overview) | Continuous update interface |
| S8 | [DiT paper](https://arxiv.org/abs/2212.09748) | Transformer-based diffusion and scaling context |

Local implementation explanations use the pinned upstream commit
`a8194610fd62f71e973cc11c426aaed8d934f9aa` and our editable framework changes
against `597b163bbc25ef1b862e7cf1499c2fceb01dcc13`. Public main-branch code may
evolve. Recent literature was checked online on December 16, 2026. No claim
about all subsequent work, acceptance of the follow-ups or availability of
their checkpoints/code is implied by their arXiv records.

Rebuild visual assets using
`python grn_presentation_assets/build_visuals.py`.
The machine-readable chart values are in
[chart_data.json](grn_presentation_assets/chart_data.json).
