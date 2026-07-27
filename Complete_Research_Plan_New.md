# Complete Research Plan
## Interleaved Mamba-Attention Decoders for Long-Context Neural Speech Synthesis
### Rathnayake R.M.S.M. — 215551P — BSc in Artificial Intelligence, University of Moratuwa

---

# 1. Introduction

## 1.1 Background
Neural Text-to-Speech (TTS) has moved from statistical parametric methods to end-to-end deep learning, with autoregressive Transformer architectures such as VALL-E [1] treating speech synthesis as a codec-token language-modeling task and achieving high-fidelity, zero-shot voice cloning via self-attention [2]. This quality comes at a structural cost: self-attention incurs O(N²) total compute across an autoregressive generation, and during decoding the key-value cache grows linearly without bound — so per-step cost rises O(N) and memory climbs steadily with duration, exhausting consumer hardware well before durations relevant to real applications (audiobooks, podcasts, long-form narration) are reached. (Note the precise claim: with KV caching, Transformer decoding *memory* grows O(N), not O(N²); the quadratic term is total compute — this distinction is measured explicitly in Section 8.)

State Space Models (SSMs), and specifically Mamba [3], offer an O(N) linear-time alternative via input-dependent selective scanning. Pure-Mamba TTS systems demonstrate strong efficiency for short/streaming synthesis, but compress all history into a fixed-size recurrent state, which theoretical and empirical work on associative recall [4] shows is structurally weaker than attention at retrieving specific, distant information — manifesting in TTS as **Speaker Drift**, the gradual loss of voice-identity consistency over long generations. (Terminology note: this study uses a single-speaker corpus, so "Speaker Drift" here denotes gradual *voice/timbre-consistency* drift of the one modeled voice — not loss of a cloned target identity as in zero-shot settings. The term is retained for continuity with the literature but is used strictly in this sense.)

## 1.2 Motivation
No existing open academic work rigorously benchmarks an interleaved Mamba-Attention decoder — inspired by the Jamba hybrid LLM [5] — specifically for autoregressive long-context speech synthesis under a controlled, multi-minute stress test. This is a genuine, narrow, and testable gap (see Section 3.6), achievable within a single-GPU, six-month BSc timeline if scoped correctly (see Section 5.3).

## 1.3 Research Gap
Existing hybrid Mamba-Attention work exists in LLMs [5], audio deepfake detection, speech enhancement, and masked-LM encoders, but not as a controlled ablation of attention placement/ratio within an autoregressive TTS decoder, evaluated specifically at the multi-minute continuous-generation regime against both pure-Transformer and pure-Mamba baselines under identical training and evaluation protocols.

---

# 2. Objectives

## 2.1 Main Objective
To design, implement, and rigorously evaluate a Hybrid Interleaved Mamba-Attention TTS decoder, determining the attention-placement configuration that best resolves the Speaker-Drift vs. Computational-Efficiency trade-off relative to pure-Transformer and pure-Mamba baselines.

## 2.2 Specific Objectives
- **O1 — Critical Review:** Analyze the O(N²) vs O(N) trade-off and its manifestation as Speaker Drift in long-context speech generation.
- **O2 — Technology Study:** Investigate interleaved Mamba-Attention design (ratio, placement) as a mechanism for restoring associative recall in an SSM backbone.
- **O3 — System Development:** Implement a parameter-matched Hybrid Decoder family, trained under an identical protocol to both baselines.
- **O4 — Evaluation:** Benchmark all variants via a multi-axis, statistically validated evaluation framework (Section 8) covering identity, content, perceptual (automatic + human CoMOS), acoustic-accuracy, and efficiency dimensions.

---

# 3. Literature Review

## 3.1 Autoregressive Transformer TTS (the Quadratic Barrier)
Vaswani et al.'s self-attention mechanism [2] underlies VALL-E [1] and FastSpeech 2 [6], enabling high-fidelity, zero-shot voice cloning by modeling global dependencies over codec tokens. However, [7] documents that these models exhibit instability in long-form generation — repetition loops, memory exhaustion — directly motivating the need for a more efficient backbone.

## 3.2 State Space Models and Mamba
Mamba [3] introduces input-dependent selective state-space scanning, achieving linear-time sequence modeling. In speech, Lee et al. [8] apply pure Mamba to streaming TTS with strong efficiency gains, and further work [9] confirms Mamba's viability for expressive synthesis — but both focus on short/sentence-level generation, leaving long-term speaker consistency unaddressed. Recent work such as MambaVoiceCloning explicitly notes that most existing Mamba-TTS systems still reintroduce attention or recurrence at inference for duration/style modeling, underscoring that a "pure" SSM TTS pipeline free of attention remains an open, only partially solved problem — which strengthens rather than undermines the motivation for a *deliberately* hybrid design.

## 3.3 Hybrid Mamba-Attention Architectures Across Domains
Jamba [5] establishes the interleaved Mamba-Transformer LLM paradigm, combining Mamba throughput with attention-based memory retrieval. This pattern has since been adapted across modalities: audio deepfake detection (interleaved Mamba-Transformer layers), speech enhancement hybrids, point-cloud processing (alternating patchwise attention and bidirectional Mamba), and masked-language-model encoders. Notably, none of these apply the interleaving pattern to an *autoregressive TTS decoder* specifically stress-tested at the multi-minute continuous-generation regime — this is the precise, defensible novelty this research targets.

## 3.4 Associative Recall Theory
Work on measuring and improving recall in efficient language models [4] provides the formal argument that pure SSMs are structurally weaker than attention at associative recall (retrieving a specific past value given a cue), while attention retains this capability regardless of distance. This theory directly predicts *why* inserting sparse attention into a Mamba backbone should restore long-range consistency — the hybrid design tested in this project is thus a direct empirical test of an existing theoretical claim, not an arbitrary architectural mix.

## 3.5 Acoustic Tokenization and Waveform Reconstruction
All architectures in this study operate on discrete acoustic tokens produced by the EnCodec neural codec [10]; waveform reconstruction is performed by EnCodec's own neural decoder. Both the tokenizer and the decoder are treated as fixed, non-varying components across every architecture compared, isolating the decoder backbone as the sole independent variable. (No separate vocoder such as HiFi-GAN is used — the codec's paired decoder is the reconstruction path.)

## 3.6 Research Gap Synthesis

| Prior Work | Domain | Interleaves Mamba+Attention? | Long-context (>3 min) autoregressive TTS stress test? | Controlled ratio ablation? |
|---|---|---|---|---|
| VALL-E [1] | TTS | No (pure Transformer) | No | N/A |
| Mamba-TTS [8], [9] | TTS | No (pure Mamba) | No (streaming/sentence-level) | N/A |
| Jamba [5] | LLM | Yes | N/A (text, not audio) | Partial |
| Audio deepfake/speech-enhancement hybrids | Audio (non-generative) | Yes | No | Partial |
| **This project** | **TTS (generative, autoregressive)** | **Yes** | **Yes (up to 10 min)** | **Yes (systematic)** |

---

# 4. Problem Statement
Neural TTS faces an unresolved trade-off: Transformers give high fidelity but quadratic total compute and an unboundedly growing KV cache, making long-form generation computationally prohibitive; SSMs like Mamba give linear scalability but suffer Speaker Drift from bounded state capacity. No existing open work systematically determines the optimal attention-interleaving ratio for an autoregressive TTS decoder under this trade-off.

---

# 5. Proposed Solution / Research Design

## 5.1 Conceptual Framework
A Hybrid Block comprising N Mamba layers followed by one attention layer ("Memory Anchor") is proposed. The central hypothesis: periodic attention insertion restores associative recall at near-negligible efficiency cost, and there exists an empirically identifiable Pareto-optimal ratio N.

**Honest scaling claim:** the hybrid's attention layers still carry a growing KV cache and O(N) per-step attention cost, so — as in Jamba [5] — the hybrid is a *constant-factor* reduction in memory and compute (proportional to the fraction of attention layers), not an asymptotic change. The research question is therefore whether a small constant fraction of attention buys back most of the Transformer's quality at a small fraction of its long-context cost, which is an empirical Pareto question, not an asymptotic one.

## 5.2 System Architecture
```
Input (Phonemes) → Text Encoder → [Autoregressive Loop: Mamba×N → Attention → Mamba×N → ... → Linear Projection] → EnCodec Decoder → Output Audio
```

## 5.3 Scope Narrowing (Design Decision)
Rather than reproducing three full systems from an unconstrained scale, this project is explicitly scoped as a **controlled ablation study**: one small, fixed-capacity Mamba/Transformer/Hybrid family, parameter-matched, trained identically on a fixed dataset subset, with the *ratio* of Mamba-to-Attention layers as the primary independent variable. This keeps the contribution real and novel (Section 3.6) while fitting a single consumer GPU and a six-month timeline.

## 5.4 Feasibility & Resource Plan
- Compute: RTX 3060 (12GB) or Colab T4/A100.
- Dataset: LJSpeech (single-speaker, tractable scale) — not the full 500GB LibriTTS-R, to keep training/generation within timeline.
- Software: Python 3.10, PyTorch 2.1, mamba-ssm, causal-conv1d, EnCodec, SpeechBrain, Whisper.

---

# 6. Methodology

## 6.1 Research Type
This is a **Design Science Research (DSR)** study [11], [12]: an artifact (the hybrid decoder) is designed to solve a stated problem (Speaker Drift under linear-cost decoding) and evaluated against explicit, multi-criteria objectives — distinct from purely theoretical or purely observational research designs.

## 6.2 Data Preparation
- Corpus: LJSpeech, phonemized (espeak-ng backend) and tokenized via EnCodec (24kHz, 75 tokens/sec).
- Deterministic sentence-level split (train/val/held-out-test), fixed random seed.
- **Extended training context:** consecutive training utterances are concatenated into sequences of 30–60 s (≈2,250–4,500 tokens), so models are trained on multi-utterance context rather than isolated short clips. This directly mitigates — though cannot fully eliminate — the length-extrapolation confound: all variants are evaluated beyond training length, and this gap is stated explicitly as a controlled limitation (Section 11).
- **Frozen long-form evaluation scripts:** 5–10 held-out *text scripts* — public-domain passages calibrated by word count to each target duration (1/3/5/10 min) — frozen *before* any model is trained and used identically across every variant. **Generated duration is always determined by script length, never by free-running generation past the end of the conditioning text** (free-running output would measure degeneration behavior, not long-context synthesis).

## 6.3 Model Implementation
- **Baselines:** VALL-E-style Transformer decoder; pure Mamba decoder — both retained unchanged as anchor points.
- **Token-modeling scope:** all variants autoregressively model EnCodec codebook 1 only (mirroring VALL-E's AR stage); waveform is reconstructed from codebook 1 via the EnCodec decoder. This reduces absolute fidelity but is *identical across every variant*, which is sufficient — and computationally necessary — for a controlled comparative study. (If time permits, a fixed, shared NAR refinement stage for codebooks 2–8 may be added on top of all variants; it is explicitly out of the core scope.)
- **Positional encoding:** all attention layers (Transformer baseline and hybrid Memory Anchors) use RoPE rather than absolute/learned positions, chosen specifically for better length generalization beyond training context.
- **Hybrid family:** one configurable `HybridInterleavedTTS` class, ratio (`mamba_layers_per_block`) as a single parameter, instantiated via one factory function for every tested ratio (e.g. 1:1, 3:1, 5:1, 7:1).
- **Fairness constraint:** all variants parameter-matched within ±3% total parameters before training begins (a tighter tolerance than the conventional ±10%, since at this model scale a 10% capacity gap could plausibly explain small metric differences).

## 6.4 Training Protocol
- Identical optimizer, learning-rate schedule, batch size, and step budget (not wall-clock time) across every variant.
- Validation loss logged every N steps; best-val-loss checkpoint retained per variant.
- Train/val curves plotted jointly to visually confirm no variant is systematically under/over-trained relative to the others.

## 6.5 Generation Pipeline
- One shared `generate_long_audio(model, script_id)` function, identical sampling strategy across all variants, used for every model × script combination; the four target durations (1/3/5/10 min) are realized by the four duration-calibrated frozen scripts, never by a free-running duration parameter.
- Acoustic tokens decoded to waveform via the EnCodec decoder; outputs saved as structured `.wav` files.
- A crash/OOM during generation is itself logged as a data point (relevant to the Transformer baseline at long durations), not silently discarded.

## 6.6 Tools & Environment
Python 3.10, CUDA 11.8, PyTorch 2.1.0, mamba-ssm 1.1.3, causal-conv1d 1.1.3, EnCodec, SpeechBrain (ECAPA-TDNN), Whisper, UTMOS/NISQA, pyworld + librosa (F0 extraction), pymcd/fastdtw (MCD with DTW alignment), an LLM-judge API (fixed model version, temperature 0) for transcript-coherence scoring, a simple web form for the CoMOS listening test, scipy (statistical tests), matplotlib/seaborn (visualization). Environment verified via a single consolidated health-check cell before any training run.

---

# 7. Implementation Plan (Notebook-Level, Full Detail)

*(This mirrors and feeds directly into the Evaluation Framework in Section 8 — implementation produces the artifacts; evaluation measures and interprets them. Each step below is engineering-focused: what gets built/run, not how it's analyzed.)*

### Step 1 — Environment & Dependency Setup
- **Objective:** A verified, reproducible training/inference environment before any research code is written.
- **Why necessary:** `mamba-ssm`/`causal-conv1d` are CUDA-version-sensitive; a silent mismatch causes cryptic failures hours into training, not at install time.
- **Activities:** Install Python 3.10, CUDA Toolkit 11.8, PyTorch 2.1.0 (cu118 build); compile `causal-conv1d` and `mamba-ssm` against CUDA 11.8; install SpeechBrain, EnCodec, phonemizer, Whisper, a UTMOS/NISQA package, `jiwer`, `pyworld`, `pymcd`/`fastdtw`, `scipy`; write one consolidated health-check script that imports everything and runs one GPU forward pass through a `Mamba` layer.
- **Inputs:** Colab/local GPU runtime.
- **Outputs:** `environment_check.py` producing a pass/fail table for every dependency.
- **Deliverable:** a single cell that, when re-run from a fresh runtime, reproduces the entire environment deterministically.
- **Risks:** CUDA/PyTorch version drift on Colab; NumPy 2.x breaking PyTorch 2.1.0.
- **Mitigation:** pin every version explicitly (`numpy<2.0` etc., as already done); keep a documented fallback to the pure-PyTorch `mamba.py` implementation if `mamba-ssm` fails to compile.
- **Best practice:** run the health check as the *first* cell every session, not assumed still valid from a previous session.
- **Common mistake:** installing packages in an order where a later install silently downgrades an earlier one (e.g. `transformers` pulling in a newer NumPy) — install in the tested order and re-run the health check after every new install.

### Step 2 — Data Preparation, Splits & Long-Form Evaluation Scripts
- **Objective:** A frozen, deterministic dataset split, an extended-context training set, and a fixed set of duration-calibrated held-out evaluation scripts.
- **Why necessary:** Without a frozen split, later comparisons risk data leakage between training and evaluation; without scripts fixed *before* any model runs, script selection can be (even unintentionally) biased toward flattering results; and without duration-calibrated *text*, there is no valid way to elicit 1/3/5/10-minute outputs (duration must come from script length, not free-running generation).
- **Activities:** Run phoneme extraction (espeak-ng/phonemizer) and EnCodec tokenization (already implemented in `extract_features.py`); write a deterministic sentence-level splitter with a fixed random seed producing train/val/held-out-test; build the extended-context training set by concatenating consecutive training utterances into 30–60 s sequences (Section 6.2); assemble 5–10 public-domain text passages, trimmed by word count so that at typical LJSpeech speaking rate they yield ≈1, 3, 5, and 10 minutes of speech, as the fixed evaluation script set; phonemize the scripts with the identical pipeline; save all splits and scripts as versioned JSON files.
- **Inputs:** LJSpeech-1.1 raw corpus; public-domain long-form text (e.g. Project Gutenberg).
- **Outputs:** `train.json`, `val.json`, `held_out_test.json`, `eval_scripts.json` (script text + phonemes + target duration), `split_seed.txt`.
- **Deliverable:** a `dataset_loader.py` update that reads from the frozen split files rather than globbing the raw feature directory.
- **Risks:** eval scripts inadvertently overlapping with training sentences.
- **Mitigation:** an automated overlap-check script run immediately after split creation, asserting zero intersection (LJSpeech source text vs. script text).
- **Best practice:** commit the split files themselves (not just the seed) so the exact split is reproducible even if the splitting code changes later.
- **Common mistake:** re-generating the split (even with "the same seed") after changing the dataset loading order — always split from a fixed, sorted file list.

### Step 3 — Model Definitions: Baselines + Hybrid Factory
- **Objective:** Parameter-matched, cleanly parameterized model implementations for every variant to be compared.
- **Why necessary:** if the hybrid variants have more/fewer parameters than the baselines, any quality difference is confounded by capacity, not architecture.
- **Activities:** Keep `valle_baseline.py` and `mamba_baseline.py` as fixed anchors; ensure every attention layer (baseline and hybrid) uses RoPE (Section 6.3); refactor `hybrid_decoder.py` so `mamba_layers_per_block` is the single ratio-controlling argument; write one `build_model(name: str)` factory function returning any of `"valle"`, `"mamba"`, `"hybrid_1_1"`, `"hybrid_3_1"`, `"hybrid_5_1"`, `"hybrid_7_1"`; run `check_params.py` across every variant and adjust `d_model`/depth until parameter counts fall within ±3%.
- **Inputs:** architecture specs from Section 5.1/5.2.
- **Outputs:** `models.py` (or equivalent) exposing `build_model()`; a parameter-count comparison table/plot.
- **Risks:** silently unmatched capacity between variants.
- **Mitigation:** treat the parameter-matching table as a required, checked artifact before any training starts — training should not begin until this table passes the tolerance check.
- **Common mistake:** matching total parameter count while leaving attention head-count or Mamba state-dimension wildly different in a way that changes effective capacity in ways parameter count alone doesn't capture — sanity-check per-layer shapes, not just the total.

### Step 4 — Fair Training Loop for All Variants
- **Objective:** Every variant trained under an identical protocol so training procedure is not a confound.
- **Why necessary:** differing step counts, learning rates, or batch sizes between variants would make any later quality comparison uninterpretable.
- **Activities:** Write one `train_model(model_name, steps, lr, batch_size)` function used identically for every variant; add validation-loss evaluation every N steps (extending the current overfit-only test); save best-val-loss checkpoints to `Checkpoints/{model_name}.pth`; log `training_log.json` per variant (final train/val loss, step count, wall-clock training time).
- **Inputs:** `build_model()` from Step 3, frozen splits from Step 2.
- **Outputs:** one checkpoint + one log file per variant.
- **Deliverable:** a joint train/val loss plot across all variants on one figure, used to visually confirm none diverged or undertrained.
- **Risks:** GPU/Colab session timeout mid-training for larger variants.
- **Mitigation:** checkpoint every N steps (not just at the end) so a timed-out run can resume rather than restart.
- **Best practice:** fix the optimizer *step* budget, not wall-clock time, as the training budget across variants, since per-step cost differs by architecture.
- **Common mistake:** giving a "problematic" variant extra training steps to "give it a fair chance" after seeing early results — this breaks the fairness protocol; if a variant underperforms under the identical protocol, that is itself a valid, reportable result.

### Step 5 — Unified Long-Form Generation Function
- **Objective:** One shared, identical generation pathway used by every trained variant to produce the real audio that all later measurement depends on.
- **Why necessary:** if generation settings (sampling strategy, temperature, decoding steps) differ across models, any downstream quality difference is confounded by decoding choice rather than architecture.
- **Activities:** Extract `generate_10_min_mamba.py`'s autoregressive loop into `generate_long_audio(model, script_id)`, parameterized to accept any built/loaded model; generation is conditioned on the full phonemized script, so output duration follows script length (never a free-running `target_seconds` parameter); loop across every trained variant × every frozen script (Step 2, spanning the 1/3/5/10-min calibrated durations); decode acoustic tokens to waveform via the EnCodec decoder; save to `Generated/{model_name}/{script_id}.wav`; log generation wall-clock time per run (feeds Step 6).
- **Inputs:** trained checkpoints (Step 4), frozen eval scripts (Step 2).
- **Outputs:** the full generated-audio artifact set — the sole evidence base for every measurement in Section 8.
- **Risks:** a long-duration run OOM-crashing partway through (expected for the Transformer baseline at long durations).
- **Mitigation:** wrap each generation call in a try/except that logs a crash as a result (model, script, duration → "OOM") rather than halting the whole sweep.
- **Common mistake:** using different random seeds or sampling temperatures per model "to get a cleaner sample" — hard-code identical decoding parameters in the shared function and log them alongside every output file.

### Step 6 — Efficiency Instrumentation: Real VRAM + Real Generation-Time Scaling
- **Objective:** Empirical, not theoretical, efficiency measurements for every variant — measuring the quantities each architecture actually differs on.
- **Why necessary:** the scaling claims must be demonstrated on real measurements, and stated precisely: with KV caching, Transformer decoding *memory* grows O(N) (not O(N²)) and *total generation time* grows O(N²); Mamba is O(1) state memory and O(N) total time; hybrids sit between with slopes set by the attention fraction. The expected empirical signature is therefore: (a) total-time-vs-length exponent ≈2 for the Transformer vs ≈1 for Mamba, and (b) memory-vs-length slopes ordered Transformer > hybrid > Mamba (all near-linear), plus possible hard OOM for the Transformer at the longest durations.
- **Activities:** Keep the existing peak-VRAM measurement (`torch.cuda.max_memory_allocated`) around each real generation call; add a wall-clock timer (`time.time()` before/after) around every generation call from Step 5 to compute genuine RTF = generation time / audio duration and total generation time per length; store all three in a shared results table keyed by model × duration.
- **Outputs:** `efficiency_results.csv` (model, duration, VRAM_GB, total_gen_time_s, RTF, OOM_flag).
- **Risks:** GPU warm-up effects skewing the first measurement per session.
- **Mitigation:** discard the first "warm-up" generation call per session from timing statistics, or run a dummy warm-up call before timed runs begin.

### Step 7 — SECS Instrumentation
- **Objective:** Replace the current simulated/hardcoded SECS pipeline with real measurement on real generated audio.
- **Why necessary:** as established in Section 8.2, this is the project's primary quality metric and must be measured, not typed in.
- **Activities:** Load each real `.wav` from Step 5; split into non-overlapping 1-minute windows; extract ECAPA-TDNN embeddings via SpeechBrain per window; compute **two** cosine-similarity series per window: (a) *drift-vs-self* — against window 1 of the same file, and (b) *distance-from-real* — against a fixed reference embedding computed once from held-out ground-truth LJSpeech audio. The second reference is essential: a model that is degraded from the very start would score deceptively well on drift-vs-self alone. Repeat across every model/script; append rows to a shared results dataframe.
- **Outputs:** `secs_results.csv` (model, script_id, duration, minute, secs_vs_self, secs_vs_real).
- **Risks:** SpeechBrain embedding extraction failing silently on very short trailing audio segments.
- **Mitigation:** assert a minimum window length before extraction; log and skip (not silently zero-fill) any window that fails.

### Step 8 — Intelligibility & Content-Coherence Instrumentation
- **Objective:** Measure content correctness, detect degenerate repetition, and score long-range realized-content coherence, independent of speaker identity.
- **Activities:** Transcribe each `.wav` from Step 5 with Whisper (long-form chunked transcription); compute WER against the known script text via `jiwer`; separately compute an n-gram repetition-rate on the raw generated acoustic token sequence (before EnCodec decoding). **LLM-based long-form coherence judge (SpeechSSM-inspired [7]):** feed the Whisper transcript alongside the source script to an LLM judge (fixed model version, fixed prompt, temperature 0) that scores, per minute-aligned segment, (a) omission severity, (b) loop/insertion severity, and (c) realized-content coherence on a 1–5 scale — capturing failure modes that aggregate WER under-penalizes (e.g. a looped passage or a skipped paragraph). *Adaptation note:* sWUGGY/sBLiMP-style lexical/syntactic probes target free-running spoken LMs and are not directly applicable to script-conditioned TTS; the judge instead measures whether the model faithfully and coherently *realized* the given script across the full duration — the long-form content-evaluation gap named in the literature review, adapted to this setting.
- **Outputs:** `intelligibility_results.csv` (model, script_id, duration, WER, repetition_rate) + `llm_judge_results.csv` (model, script_id, duration, minute, omission_score, loop_score, coherence_score).
- **Risks:** Whisper itself hallucinating on very degraded audio, inflating WER unfairly; LLM-judge score variance/reproducibility.
- **Mitigation:** manually spot-check a handful of high-WER samples to confirm the audio, not the transcriber, is the source of error; for the judge — pin model version and prompt, run each transcript twice and average, log all raw judge outputs, and human-spot-check a sample of judge scores against the audio.

### Step 9 — Naturalness & Coherence-MOS Instrumentation
- **Objective:** An automatic, no-reference naturalness signal per time window, plus a human Coherence-MOS (CoMOS) measurement targeting exactly what short-window MOS cannot see: perceptual consistency *across* a long generation.
- **Activities (automatic):** Run UTMOS (or NISQA) on **10-second sub-chunks** (MOS predictors are trained on short clips; scoring a full 1-minute window is out-of-domain for them) and average sub-chunk scores per 1-minute window, using the same 1-minute windowing as Step 7 so the metrics are directly time-aligned.
- **Activities (CoMOS listening test [19]):** a small-scale, defined human evaluation. Design: raters hear paired 30-s excerpts from the *same* generated file — one from minute 1, one from the middle, one from the final minute — and rate on a 5-point scale how coherent the later excerpt is with the earlier one (voice, style, quality). Scope kept feasible: the pre-specified primary hybrid ratio + both baselines, at the 5-min duration, across all scripts; 8–12 raters; presentation order randomized and model identity blinded; sessions capped at ~25 minutes to avoid fatigue. Raters give informed consent and responses are anonymous (noted for ethics clearance).
- **Outputs:** `naturalness_results.csv` (model, script_id, duration, minute, utmos_score) + `comos_results.csv` (rater_id, model, script_id, segment_pair, comos_score).
- **Risks:** rater recruitment/fatigue; inter-rater disagreement.
- **Mitigation:** the deliberately narrowed condition subset (3 models × 1 duration); report inter-rater agreement (Krippendorff's α or ICC) alongside means; UTMOS remains the full-coverage automatic complement across all conditions.
- **Limitation (stated):** UTMOS is a proxy for human judgment across the full condition grid; CoMOS provides the human anchor on the primary comparison only.

### Step 10 — Acoustic Accuracy Instrumentation: MCD + F0 RMSE
- **Objective:** Measure acoustic accuracy against ground-truth recordings — a metric category the long-form metrics cannot cover, establishing each variant's baseline synthesis fidelity *before* any drift effects.
- **Why necessary:** WER and UTMOS never compare against the reference recording; LJSpeech provides ground truth for held-out sentences, so reference-based accuracy is cheap to add. The long Gutenberg scripts have no ground-truth audio, so this axis runs on matched-length held-out sentences only.
- **Activities:** Synthesize every held-out-test LJSpeech sentence with every variant (same shared generation function, same decoding parameters); extract mel-cepstra and compute **MCD (dB)** [20] with DTW alignment against the reference recording; extract F0 contours (pyworld) and compute **F0 RMSE (Hz)** over voiced frames after DTW alignment; average per model across sentences.
- **Inputs:** held-out-test split (Step 2), trained checkpoints (Step 4).
- **Outputs:** `acoustic_accuracy_results.csv` (model, sentence_id, MCD_dB, F0_RMSE_Hz).
- **Risks:** DTW alignment failing or degenerating on badly degraded/degenerate outputs, producing misleading distances.
- **Mitigation:** flag alignment failures explicitly (path-length ratio threshold) and report them as failures rather than including corrupted distances in means.

### Step 11 — Full Ablation Sweep Assembly
- **Objective:** One master dataframe joining every measurement axis for every model variant.
- **Activities:** Confirm Steps 6–10 have run for every variant with zero remaining fallback/simulated branches; merge `efficiency_results.csv`, `secs_results.csv`, `intelligibility_results.csv`, `llm_judge_results.csv`, `naturalness_results.csv` on (model, script_id, duration[, minute]) keys into one dataframe; keep `acoustic_accuracy_results.csv` (keyed by sentence, not script) and `comos_results.csv` (keyed by rater × segment pair) as companion tables joined to the master at model level.
- **Outputs:** `master_results.csv` — the single source of truth for every figure/table in the thesis.
- **Risks:** silent join mismatches (e.g. inconsistent script_id naming between scripts).
- **Mitigation:** assert row counts match expectations (`n_models × n_scripts[× n_minutes]`) immediately after the join.

### Step 12 — Statistical Comparison & Final Figure Generation
- **Objective:** Convert the assembled results into the final, thesis-ready statistical claims and figures.
- **Activities:** Compute mean ± std per model per metric across scripts; **pre-specify one primary hybrid ratio** (from the literature prior, e.g. 7:1 per Jamba) before results are seen — comparisons of the *other* ratios against baselines are labeled exploratory and Holm–Bonferroni-corrected; run **Wilcoxon signed-rank tests as the primary paired test** (robust to non-normality at n=5–10 scripts), with paired t-tests reported alongside, plus Cohen's d, on SECS-at-5-min and WER; analyze CoMOS with mean ± CI per model plus inter-rater agreement (Krippendorff's α or ICC); compare MCD/F0-RMSE per model (paired across held-out sentences); report LLM-judge coherence-vs-time curves alongside WER; fit both `total_gen_time ≈ a·N^b` and `VRAM ≈ a·N^b` via log-log regression per architecture (expected: time exponent ≈2 vs ≈1; memory slopes ordered Transformer > hybrid > Mamba — see Step 6); generate the final figure set (VRAM-vs-length, generation-time-vs-length, RTF-vs-length, SECS-vs-time, WER-vs-time, naturalness-vs-time, LLM-judge-coherence-vs-time, CoMOS comparison, MCD/F0 accuracy comparison, scaling curve-fits, Pareto frontier) directly from the assembled result tables, with no manually-entered data points anywhere.
- **Outputs:** final `.png` figures + a `statistical_summary.json` (p-values, effect sizes, agreement coefficients, fitted exponents) referenced directly in the thesis text.
- **Best practice:** regenerate every figure by re-running the notebook end-to-end once before submission, to guarantee no figure was hand-edited or based on a stale intermediate run.

---

# 8. Evaluation Framework

## 8.0 Scoping Note
This is a build-and-benchmark systems study with no end users or deployment context. User-facing/adoption frameworks (TAM, UTAUT, DeLone & McLean, Nielsen heuristics, UX models, Trust-in-AI, Task-Technology Fit, Cognitive Load Theory) are therefore explicitly excluded as a deliberate methodological decision, not an oversight — see the framework-applicability table in Section 8.1. The only human involvement is the small CoMOS listening panel (Step 9), which serves as a *measurement instrument* for perceptual coherence, not a user/adoption study; informed consent and anonymity are handled as noted there.

## 8.1 Framework Applicability Table

| Framework/Theory | Fit |
|---|---|
| Design Science Research evaluation [11], [12] | Strong — methodological backbone |
| SECS [13], [14] | Strong — identity-consistency axis |
| Coherence MOS (CoMOS) [19] | Strong — human perceptual-coherence anchor, designed for long-form TTS |
| LLM-judge long-form content coherence (SpeechSSM-inspired [7]) | Strong — addresses the named long-context-evaluation gap, adapted to script-conditioned TTS |
| MCD [20] + F0 RMSE | Strong — reference-based acoustic-accuracy axis (held-out sentences) |
| Computational Complexity / Asymptotic Analysis | Strong — efficiency axis |
| Bounded-State-Capacity / Copying-Limit Theory [15] | Strong — explains SSM drift |
| Associative Recall theory [4], [5] | Strong — justifies hybrid design |
| Statistical Hypothesis Testing | Strong — required for any comparative claim |
| ISO/IEC 25010 [16] (scoped to Performance Efficiency + Reliability only) | Partial |
| XAI / attention interpretability | Optional extension |
| TAM / UTAUT / DeLone-McLean / Nielsen / UX / Trust-in-AI / Task-Technology-Fit / Cognitive Load | Not applicable (no users/deployment) |

## 8.2 Is SECS Alone Sufficient? — No.
SECS is retained as the primary identity-consistency metric (established precedent in VALL-E [1], YourTTS [14]) but must be paired with intelligibility (WER, repetition-rate), long-form content coherence (LLM judge), perceptual naturalness (UTMOS/NISQA), human perceptual coherence (CoMOS), reference-based acoustic accuracy (MCD/F0 RMSE), efficiency (VRAM/RTF), explanatory theory, and statistical validation — SECS alone cannot detect degenerate repetition, says nothing about content correctness or acoustic fidelity, and a single point estimate is not a validated comparative claim. UTMOS remains the full-coverage automatic proxy across all conditions; CoMOS (Step 9) provides the human anchor on the primary comparison, targeting long-range coherence that short-window MOS structurally cannot capture.

## 8.3 Integrated Framework Diagram
```
                 DESIGN SCIENCE RESEARCH LOOP (Build → Evaluate → Justify)
                                     │
   ┌──────────┬──────────────┬───────┴───────┬───────────┬───────────┬──────────┐
IDENTITY    CONTENT       PERCEPTUAL      ACOUSTIC    EFFICIENCY  EXPLANATORY
 (SECS)   (WER, rep.,   (UTMOS, CoMOS)   (MCD, F0)   (VRAM,RTF) (State+Recall)
           LLM judge)
   └──────────┴──────────────┴───────┬───────┴───────────┴───────────┘
                          STATISTICAL VALIDATION
                    (paired tests, effect sizes, mean±std)
                                     │
                          PARETO FRONTIER SYNTHESIS
```

## 8.4 Full Phase → Step → Sub-step Roadmap

### PHASE I — Preparation and Baseline Establishment
*Objective:* ensure every variant is trained fairly and every evaluation input is fixed before measurement.
*Why necessary:* without this, downstream comparisons are confounded by unequal training rather than architecture.

**1.1 Data Split & Fixed Long-Form Evaluation Scripts**
- Activities: deterministic split; build 30–60 s concatenated training sequences; freeze 5–10 held-out duration-calibrated scripts before any model runs.
- Inputs: LJSpeech, phonemizer, public-domain long-form text. Outputs: `train/val/eval_scripts.json` + seed record.
- Metrics: split sizes, zero overlap confirmed, script durations within ±10% of targets at reference speaking rate.
- Risk: eval-script leakage or post-hoc cherry-picking. Mitigation: automated overlap check; freeze scripts before first model is trained.
- Common mistake: selecting scripts after seeing which make a model look good.

**1.2 Parameter-Matched Model Construction**
- Activities: instantiate all variants from one factory; count parameters; verify RoPE in all attention layers.
- Metrics: parameter count within ±3% tolerance across variants.
- Risk: unmatched capacity confounds the ratio comparison. Mitigation: adjust `d_model`/depth until matched.

**1.3 Fair, Identical Training Protocol**
- Activities: identical optimizer/LR/batch/step-budget for every variant; log train/val loss.
- Risk: one variant undertrained. Mitigation: fix optimizer steps, not wall-clock time, as the budget.

### PHASE II — Long-Form Artifact Generation
**2.1 Unified Generation Function**
- Activities: one shared generation function for all variants × frozen scripts (durations set by script length, never free-running); save structured `.wav` outputs.
- Risk: inconsistent sampling temperature across models confounds quality comparison. Mitigation: hard-code identical decoding parameters, log them per output.
- Common mistake: re-rolling seeds "for a better sample" per model — destroys comparability.

### PHASE III — Multi-Dimensional Measurement
**3.1 Identity Axis (SECS):** ECAPA-TDNN [17] embeddings per 1-min window on real audio only; dual reference — minute-1 of the same file (drift-vs-self) *and* a fixed ground-truth LJSpeech reference embedding (distance-from-real); mean±std across scripts.
**3.2 Content Axis (Intelligibility + Coherence):** Whisper [18] WER + acoustic-token repetition-rate per file; LLM-judge realized-content coherence per minute-aligned segment (SpeechSSM-inspired [7], fixed judge model/prompt/temperature).
**3.3 Perceptual Axis (Naturalness + Human Coherence):** UTMOS/NISQA on 10-s sub-chunks, averaged per 1-min window (all conditions); CoMOS listening test [19] on the primary-ratio-vs-baselines subset at 5 min (paired early/middle/late excerpts, blinded, 8–12 raters).
**3.4 Efficiency Axis:** real VRAM + real wall-clock generation time/RTF; log-log curve fits of both `total_gen_time ≈ a·N^b` and `VRAM ≈ a·N^b` per architecture.
- Success indicator (3.4): fitted *generation-time* exponent for the Transformer significantly closer to 2 than for Mamba/hybrid (closer to 1); *VRAM* growth near-linear for all variants but with slopes ordered Transformer > hybrid > Mamba (KV cache vs fixed recurrent state), with possible Transformer OOM at the longest durations logged as data.
**3.5 Acoustic-Accuracy Axis:** MCD [20] (DTW-aligned, dB) + F0 RMSE (voiced frames, Hz) against ground-truth recordings on held-out LJSpeech sentences — matched-length reference-based fidelity, complementing the reference-free long-form axes.

### PHASE IV — Theoretical Interpretation
**4.1 State-Capacity Diagnostic**
- Objective: explain *why* pure Mamba drifts, not just observe that it does — grounded in bounded-state-capacity/copying-limit theory [15] and associative-recall theory [4], which predict that a fixed-size recurrent state cannot retain arbitrarily distant specifics.
- Activities: track two pre-registered internal state proxies across generation time — (a) hidden-state norm, and (b) state cosine drift (similarity of the recurrent state at time t vs t−Δ); overlay both against the SECS-decay curve from 3.1.
- Inputs: model internals during generation (hook into forward pass). Outputs: state-proxy-vs-time plots aligned to SECS-vs-time plot.
- Metrics: correlation between state-proxy plateau/drift onset and SECS-decay onset.
- Risk: proxy metrics may not cleanly correlate with perceptual drift. Mitigation: report the correlation honestly, including a null result if it doesn't hold — a non-significant correlation is still a valid, reportable finding.
- Best practice: both proxy metrics are pre-registered here, before any analysis is run, to avoid post-hoc metric shopping.

**4.2 Associative Recall Framing**
- Objective: connect the ratio-ablation results (Phase III/V) to the theoretical prediction from [4] that attention restores recall capability.
- Activities: examine whether SECS/WER improve monotonically with more attention or plateau/saturate — recall theory predicts a saturation point beyond which added attention yields diminishing returns.
- Outputs: a short discussion section explicitly mapping observed ratio-response curve shape to the theoretical prediction.
- Risk: over-interpreting a small ablation grid (4–5 ratios) as revealing a smooth saturation curve. Mitigation: state the limited ratio granularity explicitly as a limitation.

### PHASE V — Statistical Analysis and Synthesis
**5.1 Aggregation:** merge all Phase III measurements into one master dataframe keyed by model, ratio, script, duration, minute.
**5.2 Paired Significance Testing:** Wilcoxon signed-rank as the primary paired test (same scripts, different models; robust to non-normality at n=5–10), paired t-test reported alongside, on SECS-at-5-min and WER; one hybrid ratio pre-specified as primary before results are seen, remaining ratios treated as exploratory with Holm–Bonferroni correction; report Cohen's d given small sample. CoMOS analyzed as mean ± CI per model with inter-rater agreement (Krippendorff's α/ICC); MCD and F0 RMSE tested paired across held-out sentences; LLM-judge coherence reported as coherence-vs-time curves with the same paired testing at the 5-min point.
- Common mistake: reporting p-values without effect sizes at small sample sizes — or silently testing every ratio and reporting only the winner without correction.
**5.3 Pareto Frontier Synthesis:** VRAM (x) vs SECS-at-5-min (y) across all ratios and baselines, using only measured data.
- Success indicator: optimal hybrid ratio is Pareto-dominant (strictly better efficiency-quality trade-off than both pure baselines).

### PHASE VI — Reporting
**6.1 Final Figure Set:** VRAM-vs-length, generation-time/RTF-vs-length, SECS-vs-time, WER-vs-time, naturalness-vs-time, LLM-judge-coherence-vs-time, CoMOS comparison (with agreement statistic), MCD/F0 accuracy comparison, scaling curve-fits, Pareto frontier.
- Best practice: every figure caption states the number of scripts/seeds averaged and the error-bar definition (std vs 95% CI).
**6.2 Interpretive Narrative:** connect Phase IV theory to Phase III/V numbers explicitly and quantitatively (e.g. "SECS fell by X% by minute 5 for pure Mamba, consistent with the state-saturation point observed at minute Y in the State-Capacity diagnostic").
- Common mistake: presenting figures without connecting them back to the theoretical claims from the literature review — this is what separates a thesis narrative from a results dump.

## 8.5 Evaluation Matrix

| Objective | Criterion | Data Collection | Analysis |
|---|---|---|---|
| O1 Critical review | Empirical scaling exponents (time + memory) | Total generation time + peak VRAM at multiple sequence lengths | Log-log curve fits of both |
| O2 Technology study | Recall-capability behaviour across ratios | SECS-at-5-min per ratio | Wilcoxon signed-rank (primary) + t-test vs baselines |
| O3 System development | Voice consistency over long-form generation | SECS per window (vs-self + vs-real), multi-script | Mean±std, decay-slope comparison |
| O4 Evaluation/benchmarking | Combined efficiency + quality | VRAM, RTF, SECS, WER, LLM-judge coherence, naturalness, CoMOS, MCD/F0 RMSE | Pareto frontier synthesis + human/reference-based anchors |

## 8.6 Checklist
- [ ] Duration-calibrated eval scripts frozen before any model run
- [ ] Output duration always script-driven, never free-running
- [ ] Parameter-matched variants (±3%)
- [ ] RoPE in every attention layer; extended-context (30–60 s) training sequences
- [ ] Identical training protocol across variants
- [ ] All measurement on real generated audio only
- [ ] SECS (both vs-self and vs-real references) + WER + LLM-judge coherence + naturalness + CoMOS + MCD/F0 + efficiency all reported together, never SECS alone
- [ ] LLM judge pinned (model version, prompt, temperature 0) and raw outputs logged
- [ ] CoMOS: blinded, randomized, consented; inter-rater agreement reported
- [ ] MCD/F0 only on held-out sentences with ground truth; DTW failures flagged, not averaged in
- [ ] Time and memory scaling exponents fitted separately, each with confidence interval
- [ ] Primary hybrid ratio pre-specified; exploratory ratios multiple-comparison corrected
- [ ] Wilcoxon + t-test + effect size reported
- [ ] Pareto frontier from measured data only
- [ ] Length-extrapolation limitation stated explicitly
- [ ] Explicit justification for excluded frameworks stated in methodology

---

# 9. Timeline (Feb–Jul 2026)

| Month | Activity |
|---|---|
| Feb | Literature review, requirement analysis |
| Mar | Baseline (VALL-E/Mamba) implementation |
| Apr | Hybrid architecture design; Phase I (data split, parameter matching, training protocol) |
| May | Training all variants; Phase II (generation pipeline) |
| Jun (early) | Phase III (SECS/WER/LLM-judge/naturalness/MCD-F0/efficiency measurement); recruit CoMOS raters |
| Jun (late) | CoMOS listening sessions; Phase IV–V (theoretical interpretation, statistical testing, Pareto synthesis) |
| Jul | Phase VI (final figures); thesis writing & presentation |

---

# 10. Expected Outcomes and Contribution
A validated, parameter-matched ablation identifying a Pareto-optimal Mamba:Attention interleaving ratio for autoregressive long-context TTS, empirically confirming or disconfirming the bounded-state-capacity/associative-recall theoretical predictions, with a reusable multi-axis evaluation protocol (identity + content coherence + perceptual/human CoMOS + acoustic accuracy + efficiency + statistical validation) that fills the specific gap identified in Section 3.6.

---

# 11. Project-Level Risks and Mitigation

| Risk | Mitigation |
|---|---|
| `mamba-ssm` CUDA build failures on Colab | Pin exact CUDA/PyTorch versions; keep a pure-PyTorch (`mamba.py`) fallback |
| Single-GPU compute limits full-scale training | Scope to LJSpeech subset + parameter-matched small models (Section 5.3), not full LibriTTS-R |
| Transformer baseline OOM at long durations | Treat as a valid data point, not a failure to fix |
| Small held-out script sample limits statistical power | Wilcoxon primary test; report effect sizes alongside p-values; state sample-size limitation explicitly |
| All variants evaluated beyond training context (length-extrapolation confound) | Concatenated 30–60 s training sequences; RoPE in all attention layers; confound stated explicitly as a shared limitation applying equally to every variant |
| Timeline slippage | Evaluation phases (III–VI) are designed to run incrementally as each variant finishes training, not only after all training completes |
| CoMOS rater recruitment falls short or sessions slip | Condition subset already minimal (3 models × 1 duration); fallback is fewer raters with agreement statistic reported honestly; UTMOS + LLM judge retain full automatic coverage regardless |
| LLM-judge scores not reproducible across API model updates | Pin judge model version; log every raw judge response; archive prompts so scoring can be re-run verbatim |
| Compute budget exceeded (6 variants × scripts × up to 45k-token generations on a single GPU) | Pre-planned descope priority order, applied in sequence only if needed: (1) drop one exploratory hybrid ratio (4→3), (2) reduce scripts 10→5, (3) run 10-min generations on a subset of scripts only — the primary ratio, both baselines, and the 5-min endpoint are never descoped |

---

# References
[1] C. Wang et al., "Neural codec language models are zero-shot text to speech synthesizers," IEEE TPAMI, 2023.
[2] A. Vaswani et al., "Attention is all you need," NeurIPS, 2017.
[3] A. Gu and T. Dao, "Mamba: Linear-time sequence modeling with selective state spaces," arXiv:2312.00752, 2023.
[4] S. Arora et al., "Zoology: Measuring and improving recall in efficient language models," arXiv:2312.04927, 2023.
[5] O. Lieber et al., "Jamba: A hybrid Transformer-Mamba language model," arXiv:2403.19887, 2024.
[6] Y. Ren et al., "FastSpeech 2: Fast and high-quality end-to-end text to speech," ICLR, 2021.
[7] S. J. Park et al., "Long-form speech generation with spoken language models," arXiv:2412.18603, 2024.
[8] J. Lee et al., "Efficient streaming TTS acoustic model with depthwise RVQ decoding strategies in a Mamba framework," Interspeech, 2025.
[9] "MambaVoiceCloning: Efficient and expressive text-to-speech via state-space modeling," arXiv, 2025. *(Author list and arXiv ID to be verified and completed before submission.)*
[10] A. Défossez, J. Copet, G. Synnaeve, and Y. Adi, "High fidelity neural audio compression" (EnCodec), arXiv:2210.13438, 2022.
[11] A. R. Hevner et al., "Design science in information systems research," MIS Quarterly, vol. 28, no. 1, 2004.
[12] K. Peffers et al., "A design science research methodology for information systems research," JMIS, vol. 24, no. 3, 2007.
[13] C. Wang et al. (as above), VALL-E.
[14] E. Casanova et al., "YourTTS: Towards zero-shot multi-speaker TTS," ICML, 2022.
[15] S. Jelassi et al., "Repeat after me: Transformers are better than state space models at copying," ICML / arXiv:2402.01032, 2024.
[16] ISO/IEC 25010:2011, "Systems and software engineering — SQuaRE — System and software quality models."
[17] B. Desplanques et al., "ECAPA-TDNN: Emphasized channel attention, propagation and aggregation in TDNN based speaker verification," Interspeech, 2020.
[18] A. Radford et al., "Robust speech recognition via large-scale weak supervision" (Whisper), arXiv:2212.04356, 2022.
[19] Coherence MOS (CoMOS) as introduced in the CAM-TTS long-form TTS evaluation work. *(Full author list, venue, and arXiv ID to be verified and completed before submission.)*
[20] R. Kubichek, "Mel-cepstral distance measure for objective speech quality assessment," IEEE Pacific Rim Conf. on Communications, Computers and Signal Processing, 1993.
