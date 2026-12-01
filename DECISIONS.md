# Decisions

1. **Precedence**: explicit task > coding spec > method > executable checks >
   inherited conventions, as requested. The spec itself gives mathematics to the
   method; no mathematical conflict has been found.
2. **Reference filenames**: supplied `ChunkRatio_Math_Checks.*` are the actual
   executable sources; spec's Revision_Checks names are aliases from an earlier
   delivery. Preserve supplied files and hash them rather than invent fixtures.
3. **Reference numbers**: Appendix D's historical full ternary-tree table differs
   from the supplied variable-EOS script. Match the executable JSON fixtures;
   retain early EOS and report the discrepancy, not a changed research claim.
4. **Environment**: active interpreter is Python 3.15.1. Initially no torch,
   numpy, transformers or legacy training stack was installed. Stable PyPI has
   no compatible torch wheel; the official CPU nightly index supplies a cp315
   wheel. Install that into the same active interpreter (no interpreter switch).
   Record the exact nightly build and actual executed results in REPORT.md;
   initial dependency-blocked attempts are not successful smoke runs.
5. **Baseline marker**: `tbpo-baseline` was absent. Created it at the starting
   HEAD before shared changes. Source comparisons supplement (do not replace)
   unavailable runtime baseline equivalence checks.
6. **Integration**: opt-in `train.py --crpd ...` dispatch before legacy imports
   avoids the inherited Unix-only resource/FSDP/dependency initialization on
   Windows. CRPD owns its offline batch construction and loop; legacy paths stay
   unchanged. Distributed CRPD is not claimed.
7. **Research inputs**: exact checkpoint revisions, split data, judge versions,
   hardware and throughput are unresolved inputs. Fail closed for missing input;
   never fabricate benchmark scores or a measured GPU-hour estimate.
8. **Eligible measure**: prompts/states with fewer than two distinct candidates
   are recorded as skipped and excluded from policy sampling. Normalize over
   eligible prompts, then their eligible states, then all unordered pairs.
9. **Engineering settings**: the spec fixes H=512, L=32, K=4, the preparation
   recipes and weight decay=0. It does not fix CRPD alpha/lr/steps. Configs use
   alpha=.3, AdamW lr=1e-6, effective batch=128, microbatch=1, 1000 policy steps,
   20 head epochs at lr=.001 and four correction replicates. These are declared
   starting settings, not validated optima or values borrowed from teacher beta.
10. **Sampling resume**: independent semantic job seeds plus saved before/after
    RNG state make a partially written job restart identically. Completed shard
    records are immutable; interrupted uncommitted work is recomputed from its
    original seed, never from an outcome-dependent retry.
11. **Audit variant**: crpd_audit fits the main head and reports independent
    exponential-moment estimates with bootstrap uncertainty. It is diagnostic,
    takes zero policy optimizer steps, and exports the initialized student.
12. **External comparisons**: official ADPA/TVKD/DPKD/DCKD/SimPO implementations
    are not present. Do not substitute CRPD variants. Benchmark CLI plans require
    pinned external installations and official generation/annotator configs;
    generated plans are reviewable templates, not verified benchmark results.

## Review (27 October 2026)

Reviewer decisions. Each fix is in a separate `review:` commit; REVIEW.md lists them.

13. **Single target formula**: `build_targets` now calls `math.target_score`
    instead of repeating the formula inline, so one tested function defines
    `t_s(c) = delta_T + mu_hat` with terminal `mu_hat = 0`. Values are unchanged.
14. **Correction features**: the spec (§6.2) defines the feature of the state
    before `y_t` as the hidden state at position `P+t-1`. One causal forward pass
    over prefix+suffix gives all of them, and the per-prefix batch (all hidden
    layers for N prefixes of length up to P+N) cannot fit in GPU memory at H=512.
    Features are stored as binary tensor attachments to each correction shard.
    The JSON record commits only the content hash, which is verified on every
    load. This replaces JSON float lists (about 20 MB per trajectory at d=2048),
    which ruled out any LLM-scale run.
15. **Head minibatches**: the objective is unchanged (sum over a trajectory /
    H, mean over the trajectories in an optimizer step). Codex's loop took a
    single full-batch step per epoch, so the declared 20 epochs meant 20 Adam
    steps. `head_batch_size` (trajectories per step, shuffled by the
    `head-batches/<epoch>` stream) is optional and defaults to full batch,
    which keeps smoke results identical. Research configs use 64, a declared
    starting setting rather than a tuned value.
16. **Selection cadence**: reward-model selection on `select` prompts and the
    full resume checkpoint now run every `selection_interval` steps and at the
    final step. Synthetic runs default to 1. Real configs must set it, and
    research configs use 100 (10 RM selections in 1000 steps). The selection
    rule itself is unchanged and identical for every method. Resume restarts
    from the last checkpoint with its saved sampler/RNG state, so it stays exact.
17. **Ineligible prompts**: following spec §5.2, prompts with
    len(prompt)+H > the smallest model context are dropped before generation,
    and their ids are recorded in the manifest. Previously one such prompt
    aborted the run. A model without a known context length still fails closed.
18. **EOS convention**: `prepare-data` now rejects chat templates whose
    assistant turn does not contain the tokenizer EOS (for example Llama-3
    `<|eot_id|>` with `eos_token=<|end_of_text|>`). The collection sampler stops
    only at that EOS, so such a template would silently run every response to H.
19. **Audit endpoints**: spec §7.4 requires replicated audits on fixed
    endpoints, including teacher-proposed ones. The audit quota is now split
    equally between proposing sources (first source of a deduplicated
    candidate), in record order and independent of outcomes.
20. **Device and dtype per teacher**: teachers may set their own `device` and
    `dtype`. The student reference, student and head share the top-level device;
    validation enforces this. Defaults are unchanged (all FP32, one device).
    The protocol still declares FP32 because bf16 forward noise can be
    comparable to a small `log T+ - log T0`. Placing the teachers on a second
    GPU is the intended way to fit two FP32 8B teachers.
21. **Not changed**: `correction_replicates=4` (Decision 9) is kept as Codex's
    declared setting, although the spec does not require replicates in the
    training data and it multiplies correction cost by 4. Revisit it after
    measuring pilot throughput, and decide before observing returns.

## Pre-registration (NARVAL pilot)

Fixed on 27 October 2026, before any pilot collection or return was observed.

22. **Shared collection.** The three policy-training seeds share one collection. Splits,
    synthetic models, prefix pool, candidates, endpoint selection, correction rollouts, the
    head and its minibatch order all use `collection_seed` (default 0). The training `seed`
    is absent from their cache keys. Training seeds vary only policy sampling order, pair
    sampling and minibatch RNG; the policy cache key keeps `seed`. Between-seed spread
    therefore measures optimisation noise, not data-sampling noise; report it that way.
23. **No training-data replicates.** `correction_replicates = 1` in the NARVAL protocol
    configs; the spec does not require replicates. Replicated estimates stay in `crpd_audit`
    and in `diagnose-displacement`. The ADPA/TVKD configs keep their declared value 4.
24. **State subsampling.** `states_per_prompt` (int, or null for all). Positions come from
    the causal schedule of the frozen-rho prefix trajectory (every L tokens, nonterminal).
    The prompt state n=0 is always kept; the other k-1 are drawn uniformly without
    replacement with stream `state-select/<prompt_id>` from `collection_seed`. Selection
    happens inside `collect-prefixes`, before any candidate or correction exists. It reads
    only the position list, the prompt id and the seed. Pilot value: 4. Hierarchical
    weights are unchanged (1/N_prompts x 1/N_states x 1/C(K_s,2)) over selected states.
25. **Batched sampling.** One generator per row, named by the job's semantic id
    (`prefix/<prompt>`, `candidate/<state>/<source>/<i>`, `correction/<job>`,
    `exponential-audit/<job>/<r>`). `generation_batch_size` is excluded from cache keys
    because results do not depend on it. Candidate streams changed from one per source to
    one per draw, so caches from earlier revisions are not reused (the code revision is
    in every key anyway).

## NARVAL protocol (prompt 03 implementation)

26. **Second protocol, same method.** `"protocol_name": "narval"` adds validation rules but no
    mathematics: variants `crpd_main`, `crpd_raw`, `crpd_anchor` only; `correction_replicates = 1`;
    Qwen3 pairs fix `eos_token = <|im_end|>` and `enable_thinking = false`. Outside synthetic runs
    every `null` fails closed with the complete list of open inputs.
27. **Padded vocabularies.** Preflight now accepts an output layer larger than the tokenizer
    (Qwen3 pads 151,669 tokens to 151,936 logits) only when all four models have the same padded
    size. Sampling still uses softmax over every raw logit, as spec §5.3 says; trained models put
    negligible mass on padded ids, and the tiny random models do not, which is harmless.
28. **UltraFeedback splits.** The first pair per `prompt_id` (file order) is kept; later duplicates
    are listed in the split manifest. `head_val` and `select` are held out of `train_prefs` by a
    rank rule on sha256([seed, 'uf-split', prompt_id]) with declared fractions 0.05/0.05 (at least
    one prompt each), so small files cannot leave a split empty. `test_prefs` is all `test`.
29. **Synthetic runs with local checkpoints.** A synthetic config that names local model paths now
    loads them with the HF classes (narval-tiny); TinyLM is used only when no path is given.
30. **Shared cache per pair.** `cache_root` lets the three variants reuse every stage whose key
    matches. Keys already include the schedule, candidate rule, correction direction, head
    settings (now including `head_batch_size`), variant (targets) and full config (policy).
31. **Report layout is provisional.** `report --layout narval` uses the metric columns named in the
    task text. The NARVAL paper was not read here, so the exact Table 1/2 column order and metric
    variants (ARC, TruthfulQA) remain open inputs.

## Qwen3 pilot on Modal (user request, 27 October 2026)

32. **Pilot mode.** `"pilot": true` configs must list `pilot_assumptions`; validation then requires
    every training input but lets evaluation fields and reference rows stay null. The NARVAL
    protocol files are unchanged and still fail closed.
33. **Assumed recipes.** With NARVAL's SFT/DPO settings unknown, the pilot uses the launcher's
    ADPA/TVKD recipe (SFT 3 epochs/2e-5/128; DPO beta 0.05/5e-7/2 epochs/128), max_length 2048
    (examples longer than that are dropped, never truncated), Base checkpoints, and `<|im_end|>`
    forced as EOS. TF32 is enabled for SFT/DPO training only; CRPD scoring keeps full FP32.
34. **Pilot subset.** 2000 train, 200 head_val and 64 select prompts, ranked by
    sha256([seed, 'pilot', group_id]) before any generation. Teacher DPO still uses all of train_prefs.
35. **Hardware.** A GPU is attached only where a stage needs one: L40S for the 0.6B SFT and the
    diagnostic, A100-80GB for 1.7B training and for CRPD (which also holds the 8B FsfairX RM in FP32).

## Comparison with the NARVAL reference code and pilot tuning (user request, 27 October 2026)

The user pointed to github.com/PhiVanDat123/NARVAL as working reference code and asked for tuned
CRPD settings without having to follow NARVAL's. That repository holds only the NARVAL
distillation stage (`scripts/run_narval.py`); it has no SFT or teacher-DPO code to compare.

36. **No CRPD defect found by the comparison.** Differences from NARVAL are by design: CRPD scores
    rho rollouts in chunks with frozen FP32 labels, uses no log-ratio clipping and drops rather
    than truncates over-length data (spec §§5.2, 6.1). CRPD's prompt ends with the generation
    prompt and the continuation keeps EOS exactly once, which NARVAL's code also intends.
37. **Probable defect in the reference, not adopted.** In NARVAL's `apply_chat_template` (task dpo)
    `text_chosen` is the whole templated conversation, and `tokenize_row` prepends the prompt again,
    so the prompt appears twice and its second copy is scored. CRPD does not copy this.
38. **SFT turn fitting (pilot).** `prepare-data --fit-max-length N` supervises, for each ShareGPT
    conversation, the latest assistant turn whose conversation fits N tokens; earlier turns stay as
    context and no response is cut. On Deita with the Qwen3 tokenizer at 2048 this keeps 9,708 of
    9,827 conversations (17.6M tokens) instead of 532 (1.0M), which left SFT with about 15 steps.
39. **Mixed precision (pilot).** `autocast_dtype: bfloat16` (SFT/DPO) and `policy_autocast_dtype:
    bfloat16` (student forwards only) follow NARVAL's bf16 training while weights and AdamW stay FP32,
    so 5e-7 updates are not lost to bf16 rounding. `score_tokens` still log-softmaxes in FP32, and
    frozen-model scoring in collection and targets runs without autocast (rho in the policy loss: item 51).
40. **Policy schedule (pilot).** Opt-in `lr_schedule: cosine` with `warmup_ratio: 0.1` at peak lr
    1e-6 (mean about 5.5e-7, near NARVAL's 5e-7 cosine/10% warmup); `policy_microbatch_size: 8`
    changes speed, not the objective. Defaults stay constant lr and FP32, so primary configs are
    unchanged. `alpha` stays 0.3: it rescales targets and margins alike, so its best value needs a
    select-split sweep, which has not been run.
41. **Launcher limits.** SFT/DPO stages run with `retries=0` and 4 h / 16 h timeouts, and SFT/DPO and
    the policy loop print one JSON line per optimizer step so loss can be watched remotely.

## Launchers for the 8B NARVAL pairs (user request, 28 October 2026)

42. **Pair status.** All three NARVAL protocol files existed; only Qwen3-1.7B -> Qwen3-0.6B had a
    runnable launcher (`script/modal/qwen3_pilot.py`, unchanged). `script/modal/narval_pair.py`
    now runs Qwen3-8B -> Qwen3-1.7B and Llama-3.1-8B -> Llama-3.2-1B with the same stages, chosen
    by `CRPD_PAIR`, one Modal app and volume per pair. Nothing has been run for either pair.
43. **Per-pair tokenizer rules.** `chunkratio/pilot.py::PAIRS` fixes, per pair, the Base models,
    one tokenizer shared by every role, the EOS and the chat-template arguments. Llama Base repos
    ship no chat template, so all Llama roles use the Llama-3.2-1B-Instruct tokenizer (same
    vocabulary) with EOS `<|eot_id|>` and `date_string` pinned to "26 Jul 2024"; otherwise the
    template inserts the current date and prompt token ids change from day to day.
    `validate_narval` enforces both for Llama pairs once `eos_token` is set. SFT accepts an
    optional `tokenizer`/`tokenizer_revision`; DPO reuses the tokenizer the SFT checkpoint saved.
44. **Hardware.** In-repo SFT/DPO is single-GPU full FP32 AdamW, about 16 bytes per parameter
    (128 GB for 8B, plus a 32 GB frozen reference for DPO), so 8B SFT/DPO and the CRPD stage
    (two FP32 8B teachers, the 1-1.7B student with optimizer, rho and the FP32 8B RM) use B200
    (192 GB); the diagnostic uses H200; student SFT uses A100-80GB (1.7B) or L40S (1B).
    Generation batch 16 for these pairs. Memory fit and run time are unmeasured.
45. **Shared checkpoint not exploited.** With the same recipe, the Qwen3-8B pair's rho (SFT of
    Qwen3-1.7B-Base) is the Qwen3-1.7B pair's T0, as in NARVAL Table 1. The launchers do not yet
    reuse it across pairs; each pair trains its own copy.

## Published teacher pair for Qwen3-1.7B -> Qwen3-0.6B (user request, 29 October 2026)

46. **Hub teachers.** `CRPD_TEACHERS=hub` uses T0 = ayushshah/Qwen3-1.7B-UltraChat-SFT@698d09a4 and
    T+ = ayushshah/Qwen3-1.7B-Chat@2e46c30d instead of training them. The model cards are not
    evidence: `chunkratio/hub_teachers.py` rebuilds T0 + (alpha/r) B A from the published DPO LoRA
    (ayushshah/Qwen3-1.7B-Chat-LoRA@c1a6e68d) and requires every untouched tensor to be bit-identical,
    T+ to differ from T0, and every LoRA-touched element of T+ to lie within 2 ulp of the stored
    dtype of the rebuilt value. This is a provenance check of a 16-bit merge, not one of the exact
    routing identities, which stay exact. The run stops before any GPU stage if it fails.
47. **rho for hub teachers.** The official Qwen3-0.6B uses a thinking chat template whose prompt
    tokens differ from the teachers' plain ChatML, and it emits <think> blocks the teachers never
    saw. rho is therefore our full SFT of Qwen3-0.6B-Base on the first 10,000 UltraChat-200k
    train_sft conversations (the teachers' SFT corpus), turn-fitted at 2048 tokens, with the
    teachers' tokenizer and template shared by every role.
48. **Reduced hub pilot, fixed before collection.** 1000 train / 100 head_val / 64 select prompts,
    states_per_prompt 2 (the pre-registered 4 halved for cost), 300 steps x 64 pairs, RM selection
    every 150 steps, crpd_main and crpd_raw, diagnostic on 32 prompts x 8 replicates.
49. **Known contamination risk.** T+ was trained on argilla UltraFeedback-cleaned pairs, which share
    the UltraFeedback prompt pool with H4 test_prefs; held-out prompts seen by T+ must be removed
    before any held-out result is reported.
50. **Merge check measured against operands.** The first check on the published pair found every
    untouched tensor identical and 99.85% of LoRA-touched elements exactly equal to bf16(T0 + LoRA),
    but a 255.75-ulp worst case: ulp had been taken of the result, and where T0 and the LoRA update
    nearly cancel, a bf16 sum's rounding (bounded by its operands) is many ulp of a near-zero result.
    The tolerance is now 2 ulp of max(|T0|, |LoRA update|, |result|); unrelated or tampered T+ still fail.

## External code findings (user request, 1 November 2026)

51. **Rho shares the student's precision under autocast (corrects item 39).** With
    `policy_autocast_dtype`, the student ran in bf16 while `a = log pi - log rho` used rho scores
    cached in FP32, so the margin at student = rho was not zero. Rho is now rescored under the same
    autocast in `batch_loss` and in the anchor term, as teacher DPO already does in
    `preparation.py`. Chosen over dropping autocast because FP32 student memory on the A100-80GB is
    unmeasured. Cost: one extra no-grad rho forward per side and microbatch, not yet timed. Targets,
    T+/T0 scoring and collection stay FP32; the default FP32 path still uses cached scores.
52. **Diagnostic prefix cache identity.** `diagnose-displacement` keys its prefix shards by model
    fingerprints, tokenizer, prompt hash and code revision in a `prefixes-<key>` folder, as the
    pipeline does, and records the identities in `displacement.json`. Prefixes in an old
    `<output>/prefixes` folder are not reused.
53. **Forward token count.** `ForwardMeter.input_tokens` counts each forward's new non-padding input.
    Rows already finished in a batch still count, because the model really processes them.
    `forward_input_tokens_this_invocation` in earlier `diagnostics.json` files is inflated for
    KV-cached sampling. Wall times and the collection generated/scored counts are not affected.
54. **Full report completeness.** A report without `--allow-incomplete` needs every present or
    required method on both tracks, checked before the seed count. Reference rows are included
    because the specified main table has both track columns for each method.
55. **Alpha sweep rule, fixed before its results.** `CRPD_ALPHAS` trains one run per alpha on the same
    collection. The winner is the highest best-checkpoint FsfairX score on `select`, compared with
    rho's score there (`selection_baseline`, recorded as step 0 and never a selection candidate).
    Test prompts play no part. A stability run has only 16 select prompts, so a winner there is a
    lead to confirm at larger scale, not a result.
56. **Microbatch 4 for hub runs.** The first stability run ran out of memory on the A100-80GB at policy
    step 3, twice with the same numbers. Its prompts reach 1224 tokens against a median of 87, and
    right padding gives every row of a microbatch the longest width. Hub and stability scales now use
    `policy_microbatch_size: 4`; the objective is the same weighted sum over the sampled batch.
57. **x10 scale (user request, 1 November 2026), fixed before collection.** 640 train / 160 head_val /
    64 select prompts from 20,480 UltraFeedback rows, 2 states per prompt, rho SFT on 10,000 UltraChat
    conversations, 300 steps x 64 pairs, RM selection every 150 steps, alpha 0.3, generation batch 32.
    Select is 4x rather than 10x because selection generates one prompt at a time. `max_prompt_tokens:
    2048` drops longer prompts before generation (none of the 2,048 prepared rows, whose longest has
    1,973 tokens); ids are recorded in the manifest. A rule on prompt length only, never on outcomes.
58. **Alpha 0.1 at x10 scale, fixed before its result (user choice, 1 November 2026).** The stability sweep
    on 16 select prompts favoured alpha 0.1 (best -4.397; 0.3: -4.671; 1.0: -4.434; rho: -5.282). That lead is
    tested on the x10 collection by training alpha 0.1 after alpha 0.3 finishes, with the same seed, steps and
    64 select prompts. Alpha 0.1 is confirmed only if its best select score exceeds alpha 0.3's and it stays
    above rho at every checkpoint. Test prompts play no part, and the launcher code must not change between the runs.

## Correction speed (user request, 3 November 2026)

59. **Batched correction scoring.** `collect_correction` scores each generation group's suffixes with
    `continuation_increments_batch` (T+ and T0) and `trajectory_features_batch` (rho) instead of one forward
    per trajectory and role. Rows are sorted by length and cut so rows x longest row stays within
    `score_tokens_per_batch` (default 8192, read with `cfg.get`, not part of any cache key). Rows are
    left-padded with position ids, so every suffix ends at the last column: teachers return logits for the
    last max-suffix + 1 positions only, and rho returns one position's logits plus its final hidden states.
    Pending correction jobs are ordered by prefix length before grouping. Shard records keep their format.
    Values match the per-trajectory functions to 1e-5 (tests on TinyLM and a tiny HF Llama), not bit for bit.
60. **Sampler rows leave the batch when finished; GPU sampling declined.** `generate_batch` drops a row
    and its KV-cache entries once it samples EOS or reaches its budget, and copies one softmax for the whole
    batch to the CPU per step instead of one per row. Draws still use each row's CPU generator, so the saved
    `rng_before/after` states stay portable and resume stays exact. Sampling on the GPU was not adopted:
    CUDA generator states differ from the CPU streams, so every collected token would change and the stored
    stream states could not be replayed on another machine. Item 53 changes accordingly: finished rows no
    longer count in `ForwardMeter.input_tokens` because they are no longer forwarded.
61. **Revision of uncommitted code (superseded by item 65).** Launch revisions were `git HEAD` plus `-dirty`,
    which does not change when uncommitted code changes, so shards of different code could share a cache key.

## hoangducanh trio and external review (user request, 3 November 2026)

62. **Published NARVAL-matching trio (`CRPD_TEACHERS=hda`, pair `qwen3_1p7b_to_0p6b_hda`).** T0 =
    hoangducanh1865/qwen3-1.7b-deita-sft-student, T+ = hoangducanh1865/qwen3-1.7b-ultrafeedback-dpo-teacher,
    rho = hoangducanh1865/qwen3-0.6b-deita-sft-student, pinned to full commits in `chunkratio.pilot.HDA_CHECKPOINTS`.
    Chosen because on Winogrande 5-shot and TruthfulQA-MC2 0-shot (lm-eval 0.4.9.2, bf16) the 1.7B pair is within
    0.6 points of the NARVAL Table 1 teacher rows and rho within 1.4 points of its SFT row
    (script/modal/benchmark_eval.py). Nothing is trained before CRPD. T+ has no model card: its trainer_state shows
    1 epoch of DPO on 57,673 UltraFeedback pairs, with rewards near 0 at step 1, but does not name the reference.
    Without a published LoRA, `hub_teachers.nearest_reference` checks only that T0 is strictly the nearest of
    {T0, Qwen3-1.7B-Base, Qwen3-1.7B} to T+ in relative L2. That is evidence, not proof, and is recorded as such
    in every config's assumptions; the run stops if it fails.
63. **EOS of the trio.** The three tokenizers declare `<|endoftext|>`, but their shared ChatML template ends each
    assistant turn with `<|im_end|>`, and greedy decoding of rho ends with `<|im_end|>` (checked on two prompts).
    `<|im_end|>` is therefore the EOS of every role. `load_models` now sets a declared `eos_token` on every
    tokenizer, as prepare-data and SFT already did; an `eos_token` outside the vocabulary fails.
64. **Duplicate groups over the whole input.** `prepare_prompts` joins rows that share token ids or a group_id
    transitively (union-find) before deduplication, so prompt X in groups A and B makes B's other prompts part of
    X's group, and any split difference inside a group fails. Rows without a split take one hashed split per
    group (its smallest alias), which equals the previous rule for prompts without duplicates.
65. **Code identity.** `code_revision()` is the commit plus `+src.` and a hash of the chunkratio sources with LF
    line endings. Two different uncommitted versions never share a revision, and therefore never share stage
    cache keys. All earlier caches are keyed without it and are not reused.
66. **Policy resume and the step budget.** With warmup or cosine the learning rate depends on `steps`, so for
    those schedules `steps` is part of the policy checkpoint identity and a run cannot be extended on resume.
    A constant schedule without warmup can still be extended. A checkpoint past the requested steps is refused
    instead of being reported as the requested count.
67. **Launcher completion.** `qwen3_pilot.py` and `narval_pair.py` skip a run only when its marker exists and
    its `resolved_config.json` equals the config about to run. Another config's results in the same output
    folder stop the launcher instead of being skipped.
68. **NARVAL report completeness.** `report_narval` refuses rows without a seed, duplicate (method, pair, seed)
    rows and mixed `protocol` fields. Without `--allow-incomplete` it also needs every Table 1/2 metric per row
    and three seeds for crpd_main and crpd_raw, as `report_tables` already did.
69. **Selection against rho (diagnostic, opt-in fallback).** The RM selector records per-prompt rewards; with
    `selection_baseline` the policy result reports `improved_over_reference` and the paired per-prompt
    difference of the best checkpoint from rho (mean, normal 95% interval, wins/losses). Opt-in
    `selection_fallback_to_reference` exports rho when no checkpoint beats it and reports `selected: reference`.
    It is a different selection rule from the primary protocol and must be named when used.
70. **Sibling correction audit (diagnostic only).** `diagnostics.json` gains `correction_audit`: for the frozen
    pairs, the spread of mu_hat differences against delta_T differences and the measure-weighted share of pairs
    whose preferred side mu_hat flips, by proposing sources; for head_val endpoints of one state, the centred
    correlation and R^2 of mu_hat with single-rollout returns by endpoint source, with prompt-bootstrap 95%
    intervals. The head objective and its selection are unchanged; a head trained or selected for sibling
    differences would be a separate variant.
71. **Scoring compute.** `score_batch` (candidate scoring, policy training, anchor, coverage) left-pads with
    position ids and asks the LM head only for the last longest-chunk + 1 positions (`tail_logprobs`, shared
    with correction scoring), instead of [rows, width, vocab] logits with gradients. Masks are unchanged: prompt
    and padding unscored, first EOS scored once, later tokens not. Pair diagnostics in evaluate run in
    microbatches of `diagnostic_batch_size` (default 32) with the same hierarchical weights, and build_targets
    computes the mu_hat features of a state's siblings in one forward. Values match the previous code to float
    tolerance, not bit for bit. No A100 timing exists yet.
72. **bf16 rho rescoring kept.** Caching rho scores per pair in bf16 was not adopted: under autocast a score
    depends on the microbatch it is computed in, so a cache would break the exact zero margin at student = rho
    that item 51 restored. The rescoring forward is now tail-only (item 71), which removes most of its cost.

## Second review of 2775bc1 (user request, 3 November 2026)

73. **hda reference is an assumption, not a verification (corrects item 62).** The weight check shows T+ is
    0.00044 (relative L2) from T0 against 0.0085 from Qwen3-1.7B-Base and 0.054 from Qwen3-1.7B, which supports
    T0 as T+'s DPO reference but does not prove it. The hda launcher now writes `teacher_reference_evidence.json`
    (`supported`, never `verified`), keeps `teacher_dpo_reference_verified: false`, and records
    `teacher_dpo_reference_assumption` (status `assumed`, claim, evidence, reason) in every config, so the
    manifest of every hda run carries it. `validate` accepts an unverified reference only for a pilot with that
    block and non-empty evidence; non-pilot runs still need verification.
74. **Launcher completion also checks code (amends item 67).** `finished()` in both launchers also requires the
    run's `manifest.json` to record the revision this code would record (`artifacts.code_revision(commit)`,
    now shared by pipeline and launchers). Results of other code are not finished: the run repeats, and its
    stage cache keys keep old shards out.
75. **Per-source sibling correlation (corrects item 70).** Centring by state does not centre one endpoint source
    or a bootstrap draw, so `_corr_r2` now takes Pearson correlation around the subset's own means; R^2 compares
    the given predictions with the labels around the subset's label mean. A case with Pearson -1 per source and
    +0.8 pooled is a test.
76. **Fallback metadata (amends item 69).** `selection_score` is always the score of the exported model and
    `best_checkpoint_score` that of the best trained checkpoint; with the fallback enabled the rule is named
    `select_mean_reward_with_reference_fallback`, and an exported rho reports rho's select score.

## Session of 3 November 2026: speed and the compact configuration (user requests)

77. **Speed-only changes (no change to any result).** RM selection generates the select prompts in
    left-padded batches (`selection_generation_batch_size`, 16 for hda runs; 1 is the original rule) and the RM
    is read on the first selection call, so an evaluate stage after a finished policy never loads it. The
    candidate and correction stages write `timing_<stage>.json` (CUDA-synchronized seconds per phase). hda x10
    uses `generation_batch_size` 48 and `policy_microbatch_size` 6. A smoke rerun with this code reproduced every
    `diagnostics.json` field of the earlier smoke except wall time.
78. **Compact configuration (user request; conflicts with the K=4 hard constraint in CLAUDE.md, explicit user
    instructions take precedence).** Opt-in keys, defaults unchanged: `candidates: 2` draws one rho and one T+
    sibling (draw i of a source keeps its stream, so the K=2 siblings are the first draws of K=4);
    `correction_seeds: endpoints` drops the prefix seeds (the head is queried only at candidate endpoints);
    `head_positions: boundary` fits the head only on rollout states on the chunk grid, (n + t) % L == 0, where
    every nonterminal endpoint lies. The launcher's `CRPD_COMPACT=1` sets these with `endpoint_fraction: 1`
    (every nonterminal endpoint is rolled out once), 2 states per prompt and selection every 50 steps (one pair
    per state makes the pool about six times smaller), and tags outputs and cache `-compact`. Compact results
    are a deviation from the protocol and are reported as such.

79. **Isolated fast x10 v1 (explicit user request, 4 November 2026).** Keep the pinned HDA
    1.7B teacher pair and 0.6B rho, H=512/L=32, raw categorical sampling, FP32 frozen
    scoring and matched student/rho autocast. Reuse the compact K=2/endpoint-only R=1/
    boundary-head protocol as an explicitly labelled deviation, with 100 policy steps,
    effective batch 64, alpha .03, lr 1e-6 and select-split RM at steps 0/50/100.
    Cross-state candidate scoring is opt-in (`batch_candidate_scoring`), bounded by
    `score_tokens_per_batch`; generation streams/deduplication are unchanged, while
    real accelerator batch-shape rounding is checked rather than claimed bit-identical.
    A bounded CPU feature cache avoids repeated attachment verification/reads during
    head epochs. Feature-only forwards request one logit position, not the entire prefix.
    Pretrained student export remains mandatory; `save_student_state_dict=false` skips
    the redundant second weights export only in this run. `chunkratio.fast_run` snapshots
    x10 prompts and writes a completion marker bound to config, source and exported-file
    SHA256 hashes only after all training diagnostics succeed. It never treats an early
    manifest as evidence of completion. Main/raw share compatible collection artifacts.
    `script/modal/crpd_fast_x10.py` uses its own app/volume, reads the existing x10 volume
    read-only, performs real-GPU score/initial-margin checks before training, and never
    publishes/pushes. Validation selects checkpoints; fixed Winogrande/TruthfulQA and
    a preselected student-held-out RM sample are evaluated afterward. Teacher exposure
    to those RM test prompts is not verified. This is x10, not full-scale training.

80. **Budgeted unattended smoke suite (4 November 2026, explicit user request).**
    Replace the potentially retried x10 orchestration with `script/modal/crpd_overnight.py`.
    With another smoke app running and no clarification received, leave it untouched,
    wait for it to finish (at most one hour), and reserve USD14.55 of GPU work plus
    USD0.45 for bounded CPU orchestration. This is resource/deadline-based protection,
    not a provider-side workspace billing cap. Each GPU job reserves its full timeout
    plus 180 seconds at USD4.50/A100-hour or USD3.00/L40S-hour before submission, with
    no refunds or logical retries. CPU/RAM have hard limits. GPU preemption may still
    happen; subprocesses retain an absolute deadline and overdue calls are cancelled
    by a non-preemptible CPU controller. Four recipes use 64/16/16 prompt groups and
    30 policy steps: compact main, raw, main with all-position head loss, and main
    with alpha .01/lr 5e-7. A positive select-RM gain may promote one to 256/64/32
    groups and 60 steps; this is exploratory. Only a positive medium validation gain
    triggers fixed test reporting (32 RM prompts, Winogrande and TruthfulQA).
    Reviewed package c784e569e184ca1f includes the separately edited correction batch
    knob; its default is unchanged. This is neither full-data training nor evidence
    that CRPD is superior. Every outcome, including timeouts, remains in the ledger.
81. **Sampler in the collection keys (bug fix).** `gpu_sampling` changes which tokens are drawn but was not in
    the collection cache keys, so switching it on a shared cache would have reused the other sampler's
    rollouts. `pipeline` now adds `sampler: gpu-inverse-cdf-fp64` to the common dependencies when it is set
    (default runs keep their keys; grouping/batch sizes never enter keys). The turbo x10 run used its own
    `cache-turbo` and is unaffected. Regression test `test_sampler_choice_is_part_of_every_collection_key`
    (fails without the fix).
82. **Launcher stage list.** crpd_raw and crpd_suffix no longer run collect-correction and fit-head, which only
    reloaded the three models (about 7–9 minutes in the turbo x10). `CRPD_ONE_PROCESS=1`, implied by
    `CRPD_TURBO=1`, runs validate-config then one `evaluate` call, loading the models once; per-phase
    collection seconds remain in `timing_*.json`.
83. **Shared-prefix scoring (opt-in `shared_prefix_scoring`).** `scoring.sibling_logprobs` runs each prefix once
    with its cache, repeats the cache rows for the prefix's chunks and scores them on it, with score_batch's
    masks. Used for candidate scoring (`fast.score_candidate_siblings`, at most `score_max_states`=48 states
    per forward because sibling FP32 logits otherwise grow with short prefixes) and for the policy pair
    scores of student and rho (c and d on one prefix pass; rho always recomputed the same way, so the margin
    is exactly zero at initialization). Tests: scores and gradients equal score_batch on TinyLM and a KV-cache
    Llama; end-to-end crpd_raw run equal to the default in FP32 and bf16. A100 measurements: T+ scoring of
    1,600 siblings 24.0 s vs 58.4 s (max difference 7.6e-4 nats, 33 GB); 128-pair policy step 2.89 s vs
    4.05 s at token budget 8192 (50 GB). `CRPD_TURBO=1` turns it on. Not adopted: a faster selected-token
    log-prob (about 1% of scoring FLOPs) and batched RM scoring (10-20 s per selection, padding risk).
84. **End-of-turn token unscored (opt-in `score_end_token: false`; user request; deviates from the hard
    constraint "include sampled EOS exactly once", explicit user instructions take precedence).** Diagnosis
    of the turbo crpd_raw x10 student: 0% EOS and 1,024-token responses on the 64 held-out prompts (rho
    98.4%, 247 tokens), 4-gram repetition 34% vs 15%, held-out RM -0.64 [-1.43, 0.11] vs rho. Cause: the hda
    T+ ends 26 of 32 greedy responses with <|endoftext|> (T0 and rho end all with <|im_end|>) and writes
    422 vs 214 tokens; at rho's own response ends T+ gives <|im_end|> log p -20.5 vs T0 -0.75, so pairs with
    one ending side (12.9% of the training weight) preferred the ending side only 8.2% of the time. The
    content signal is sound: on 256 independent UltraFeedback pairs delta_T ranks chosen above rejected 69.5%
    (T+ alone 56.6%, longer-wins 53.1%, correlation with length difference 0.07). With the option off, the
    first EOS and everything after it are unscored for every role (targets, student and rho margins), so
    ending is neutral and the student keeps rho's ending behaviour; the setting enters the candidate cache
    key. Launcher: `CRPD_NO_END_TOKEN=1`. The hda trio therefore violates the identical end-of-turn
    assumption; this is a workaround, not a verification of T+'s DPO reference.

## Session of 5 November 2026: consistency fixes and the gamma variant (user requests)

85. **Unscored end token: consistency fixes (bug fixes, results of finished runs unchanged).** (a)
    `script/modal/pd_diagnostics.py` section A scored the student and rho margins with the end token while the
    targets of a `score_end_token: false` run omit it; it now takes the rule from `resolved_config.json` and
    records it (`pair_margin_end_token_scored`). Sections B and C are unchanged. The `pairs` section of the
    earlier noend diagnostics is therefore not comparable with its targets; its held-out RM, EOS rate, length
    and repetition are unaffected. (b) `candidate_coverage` compared a student mass scored with the end token
    with rho's cached mass scored without it; both are now actual chunk probabilities (end token scored
    once), rho being rescored when the run leaves the end token unscored (`end_token_scored: true`). (c)
    Correction returns, the head and the exponential audit always score the end token, so
    `score_end_token: false` is now rejected for every variant except crpd_raw and crpd_suffix instead of
    silently mixing the two rules. (d) `verify_hda_teachers` reuses earlier evidence only when its recorded
    `sources` equal the current `HDA_CHECKPOINTS`, so a replaced teacher pair is checked again. Tests:
    `test_unsupported_gamma_and_end_token_combinations_fail_closed`,
    `test_candidate_coverage_scores_end_token_for_student_and_rho`.
86. **crpd_raw with a scaled teacher gap (opt-in `teacher_gap_scale` = gamma; user request; a new variant
    setting, not the protocol).** Diagnosis of the hda x10 raw students: the student is asked to reproduce the
    full teacher log-ratio gap (tens of nats per chunk) and drifts far from rho (no end of turn, 4-gram
    repetition 35%). With gamma in (0, 1], raw targets are t_gamma(c) = gamma * delta_T(c), so
    p = sigmoid(alpha * gamma * (delta_T(c) - delta_T(d))) while the student margin m = alpha * (a_c - a_d) is
    unchanged. Lowering gamma differs from lowering alpha: it changes the gap the student must match, not only
    the label temperature. The cached teacher log-probs are kept, so collections are shared; gamma enters the
    target key only when it is not 1 (gamma = 1 keeps every key and is the original target bit for bit), and
    the policy key carries the whole config. Only crpd_raw accepts gamma < 1: main would need
    gamma * (delta_T + mu_hat), and the shortcut rho = T0 => zero correction holds for the current target, not
    for a scaled one in general. Launcher: `CRPD_GAMMAS=1,0.3,0.1` with `CRPD_ALPHAS` and
    `CRPD_VARIANTS=crpd_raw`; runs are named `crpd_raw-alpha0p03-gamma0p3`, gamma = 1 keeps its old name and
    runs first so the others reuse its collection. Selection stays on the select split; held-out prompts only
    confirm. Wording correction: CRPD as implemented is offline distillation on data generated once by the
    frozen reference rho and the teacher T+, not on-policy in the updated student. UltraFeedback preference
    labels come mainly from GPT-4 ratings, so they are called available preference labels, not human labels.
    Tests: `test_teacher_gap_scale_scales_raw_targets_only`, `test_gamma_sweep_shares_collection_and_keys_targets`,
    `test_gamma_sweep_names_and_guards`.
87. **CRPD time optimizations that keep results (user request, 5 November 2026).** Reviewed against the code and
    the gamma runs (gamma 1: 36.8 min with collection, collect-candidates 601 s for 1,513 states; gamma 0.1:
    22.7 min reusing it). (a) Collection, correction, head and target keys carry `cache_revision` (hash of the
    chunkratio sources + Python, torch and transformers versions) instead of the git commit. The gamma
    collection was keyed `d192806-dirty+src.ef4f37bd` while HEAD 1c21d1d has the same sources, so a commit alone
    forced a recollection. Manifests and the policy key keep the full code_revision; any source or library
    change still gives new keys. Existing caches get new key names (they were reachable only from their own
    commit). (b) `collection_splits: ['train']` (crpd_raw and crpd_suffix only; validated): the head_val prompts
    are not collected. Each prompt has its own stream and shard, so train states, candidates, pairs, weights,
    targets and the trained student are identical (test); at x10 this skips 160 of 800 collected prompts. A
    store that also holds head_val shards returns the configured splits only. `candidate_coverage` and
    `counts.states` then cover train states only. (c) Launcher `CRPD_CACHE_TAG` names the cache apart from
    `CRPD_OUTPUT_TAG` (unset: unchanged behaviour). Turbo crpd_raw/crpd_suffix set `collection_splits: ['train']`
    and `save_student_state_dict: false` (the HF export holds the same weights). (d) `cost.stage_seconds` and
    selection `generate_seconds`, `rm_load_seconds`, `rm_score_seconds` record where wall time goes (timing only).
    Not done: lazy loading of the teachers when every collection stage is cached (needs trusted fingerprint
    records; estimated 1-2 min per reuse run, to be measured with (d) first); precomputed rho log-probs (pairs
    are seen about 2.7 times at x10 but about once in a full-data epoch, so little gain at full scale, and the
    exact-zero initial margin depends on scoring rho exactly as the student); smaller K or fewer steps (they
    change the data or the training, not the speed of the same method). Tests:
    `test_train_only_collection_keeps_raw_pairs_and_student`, `test_shared_store_gives_only_configured_splits`,
    `test_collection_splits_validation`, `test_cache_keys_ignore_commit_but_follow_sources`,
    `test_cache_tag_is_independent_of_output_tag`. Follow-up from an external (Codex) review: `collect_candidates`
    returned every record of a shared store (head_val included) and the cost counts read every prefix shard;
    both now follow the requested states/splits, and a full evaluate on a shared cache equals a fresh train-only
    run (counts, cost, coverage). `ShardStore.records()` read each shard twice (once for the job id, once in
    get()); it now reads once with the same name, job-id and checksum checks (`test_store_records_detect_corruption`).
88. **Post-training diagnostics per candidate and RNG digests in shards (user request, 5 November 2026; from the
    Codex review, items 2 and 3).** Neither changes data, targets, loss or gradients. (a) `pair_diagnostics`
    scores every candidate that appears in a pair once per model (`ChunkRatioTrainer.candidate_logps`, the
    training rule: student precision, end-token rule, one shared prefix pass per state with
    shared_prefix_scoring, cached FP32 rho exactly where pair_terms reads it), then evaluates pair_loss and the
    diagnostics for all pairs from those scores. x10: 4,770 candidates scored instead of 14,216 pair sides
    (about 3x fewer); at full data the saving grows with the pair count. Groups keep the former chunk-row
    budget. Values equal the per-pair pass up to rounding of the grouping
    (`test_pair_diagnostics_score_each_candidate_once`: default, shared prefix, unscored end token, token budget).
    (b) Shards record `rng_digest` (sha256 of the generator state bytes) instead of the state as a JSON integer
    list (19 KB each, eight per candidate shard). The before-state is that of `stream(seed, name)` and the
    after-state follows by replaying the job, so the digests identify both
    (`test_shards_record_rng_digests_that_replay`). Candidate shards: about 142 KB -> 2.3 KB in the smoke cache;
    x10 about 236 MB -> 4 MB of JSON written and read. Keys carry `rng_record: sha256`, so no store mixes the
    two formats. Nothing read the stored states.
    Measured on nuocb0739 (gamma 0.1 rerun `crpd_raw-alpha0p03-gamma0p1-g01`, 5 November 2026): 37.4 min including
    a first download of the 8B RM; stage seconds: collect_prefixes 171, collect_candidates 487 (601 with
    head_val before), post_training_diagnostics 102, train_policy 1,360 of which selection 687 (generation 235,
    RM load/transfer 375, RM scoring 77). Correction to 87(b): on the GPU the train records are not bit-identical
    after dropping head_val, because token-budget generation groups change and batched FP32 logits round
    differently near sampling boundaries (7,119 pairs vs 7,108; CPU tests with fixed grouping are identical).
    The draws remain exact categorical samples of the same distributions; select RM +1.12 [0.46, 1.78] (43/21)
    vs +1.18 [0.49, 1.86] (46/18) before.
89. **Gamma sweep 0.1 / 0.05 / 0.03 and the pinned best run (user request, 6 November 2026).** x10, alpha 0.03,
    150 x 128, nuocb0739, one collection (`CRPD_CACHE_TAG=shared`; the 0.05 and 0.03 runs collected nothing new,
    about 20 min each instead of 37). Select RM vs rho (choice split): 0.1 +1.12 [0.46, 1.78]; 0.05 +1.00
    [0.34, 1.65]; 0.03 +0.66 [0.09, 1.23]. Held-out test (64 prompts, confirmation only), student vs rho:
    0.1 RM +0.77 [0.02, 1.51] (40/24), EOS 82.8%, length 526, repetition 26.7%; 0.05 RM +0.54 [-0.20, 1.28]
    (43/20, sign p = 0.005), EOS 92.2%, length 370, repetition 21.3%; 0.03 RM +0.16 [-0.56, 0.88] (30/33),
    EOS 89.1%, length 388; rho EOS 98.4%, length 247, repetition 15.0%. `pd_diagnostics` now also reports
    per-prompt values and a length-controlled RM difference (measurement only): for 0.05 the RM difference
    falls with length (slope -0.0056 per token, correlation -0.33), the OLS difference at equal length is
    +1.23, and on the 59 prompts where both ended with EOS it is +0.93 (42/16, sign p = 0.001), so the gain is not
    a length artifact. Winogrande (hf fp32): 0.1 58.01 (rerun), 0.05 57.85, 0.03 58.09, all within noise of rho
    57.85 and of NARVAL riskkd 58.72. Rule applied: among runs whose held-out behaviour passes (EOS >= 90%), the
    best select score wins: gamma 0.05. Gamma 0.1 keeps the larger held-out RM gain but fails the EOS gate.
    Open: length is still 1.5x rho and repetition 21% vs 15%; the gamma 0.1 pd_diagnostics rerun with the
    length-controlled fields did not write a new file (the old result stands).
90. **2,000-prompt pilot of gamma 0.05 (user request, 6 November 2026), fixed before collection.** Launcher scale
    `x30` (own app and volume `crpd-qwen3-pilot-hda-x30`): crpd_raw, alpha 0.03, gamma 0.05, all turbo settings,
    2 states per prompt, 2,000 train prompts (train-only collection), batch 128, 450 steps (about x10's 2.7 passes
    over the pairs: about 22k pairs x 2.6), RM selection on the 64 select prompts every 150 steps plus the rho
    baseline. Same 20,480 UltraFeedback rows as x10, so the hash-ranked splits agree: identical 64 select and 64
    test prompts, and the train prompts contain x10's 640. Run name `crpd_raw-alpha0p03-gamma0p05-p2k`. After
    training, a server-side chain (`script/modal/eval_vukien/pilot_benchmarks.py::after_pilot`) starts held-out
    `pd_diagnostics` and Winogrande (5-shot) + TruthfulQA-MC2 (0-shot), hf fp32, lm-eval 0.4.9.2, for the pilot
    student, the x10 gamma 0.05 student, rho and NARVAL riskkd, with paired tests. Cost estimate from the measured
    x10 stage times: collection about 34 min (3.1x x10's 658 s), training about 34 min (4.5 s/step), selections
    about 18 min, other about 10 min: about 1.6 h on an A100-80GB at about $3.46/h with RAM and CPU (about $5.5),
    plus held-out diagnostics and benchmarks about $1.5: about $7-9 in total. nuocb0739 had used $12.08 of credit
    this month before launch.
91. **2,000-prompt pilot result (6 November 2026).** `crpd_raw-alpha0p03-gamma0p05-p2k` (x30, nuocb0739): 22,381 pairs,
    best select checkpoint at step 150 of 450 (select RM vs rho +0.81 [0.18, 1.44], 44/20; steps 300 and 450 lower).
    Held-out (same 64 test prompts as x10): RM +0.55 [-0.10, 1.24] (35/29, sign p = 0.48), EOS 90.6%, length 389,
    repetition 24.3%; at equal length +0.85, both-EOS +0.77 (33/24). x10 gamma 0.05 had +0.54 (43/20), EOS 92.2%,
    length 370. Winogrande 58.33 (rho 57.85, NARVAL riskkd 58.72); TruthfulQA-MC2 45.39 (rho 45.91, difference
    -0.53 [-0.88, -0.21]; riskkd 45.15, while the paper reports SFT 45.92 and NARVAL 48.19). Three times the
    prompts did not improve on x10. Measured cost: 78.7 min for the restarted invocation (collection 23 min,
    training 4.33 s/step, 4 selections 13 min, post-training diagnostics 5 min); one preemption at 11:10 lost the
    first attempt's uncommitted collection. Credit used this month rose from $12.08 to $23.20 with this pilot and
    the day's evaluations. Full data (about 55k prompts, one pass) would take about 17-19 GPU-hours (about $60-70)
    and needs periodic volume commits first.
92. **Checkpoints from the authors' repos, and same-source pairs (user request, 6 November 2026; fixed before the
    runs).** (a) `HDA_CHECKPOINTS` now names the vukien2301 repos listed in `riskKD_hf_checkpoints.xlsx` (student
    init qwen3-0.6b-deita-sft-student @ df3f07e9, SFT teacher qwen3-1.7b-deita-sft-student @ 68735fe3 "also the
    SFT teacher of the Qwen3-0.6B setting", DPO teacher qwen3-1.7b-ultrafeedback-dpo-teacher @ 3ebd9cf9). Every
    file equals the hoangducanh1865 copies used so far except training_args.bin, so weights, tokenizer, config and
    template, and therefore results, are unchanged. (b) Diagnosis: with t = delta_T = log T+ - log T0, a chunk
    proposed by T+ has E[delta_T] = KL(T+||T0) >= 0 whatever its quality, so rho-T+ pairs mostly encode the
    proposer (99.8% prefer the T+ side; 66% of the training weight) and the student copies T+'s length and
    repetition (gamma 0.05: length 370-389 vs rho 247, repetition 21-24% vs 15%). Opt-in `pair_sources`
    (crpd_raw only, validated, in the target key when not 'all'): 'within' trains on pairs whose candidates share
    a proposer (rho-rho, T+-T+); 'student_ref' on rho-rho only; the hierarchical measure is renormalised over the
    kept prompts, states and pairs ('all' reproduces the protocol pairs and weights exactly; tests
    `test_pair_sources_filters_pairs_and_renormalises`, `test_pair_sources_validation`). This deviates from the
    K=4 sibling measure (DECISIONS records it as a user-requested variant setting, not the protocol). Plan at x10
    (nuocb0739, about $4.5 of the about $7 left): `CRPD_PAIR_SOURCES=within`, gamma 0.05 (only the pair rule
    differs from the pinned run) and 0.1 (more signal once the source bias is gone), chosen on select RM; held-out
    pd_diagnostics on both. Success means held-out RM above the pinned run with EOS and length closer to rho.
93. **Multi-GPU server launcher for the three NARVAL pairs (user request, 6 November 2026).** `script/server/run_pair.py`
    (Linux `run_pair.sh`, Windows `run_pair.ps1`, guide `docs/SERVER.md`) runs CRPD outside Modal on 2-4 GPUs for
    qwen3_1p7b_to_0p6b, qwen3_8b_to_1p7b and llama31_8b_to_llama32_1b, on the riskKD authors' checkpoints pinned in
    `chunkratio/riskkd.py` (from riskKD_hf_checkpoints.xlsx; within each pair one tokenizer, vocabulary and chat
    template, checked on the Hub; EOS <|im_end|> for Qwen, <|eot_id|> for Llama, whose template inserts no date, so
    the protocol's pinned date_string leaves the prompt tokens unchanged, checked). Stages prepare, verify
    (weight-space evidence for T0 as T+'s DPO reference, recorded as an assumption), collect, train, heldout,
    benchmarks; each resumable. Multi-GPU use changes no result: (a) opt-in `collection_shard {index, count}`
    splits prefixes, candidates and correction jobs by a hash of the prompt id across worker processes on one
    cache; the shard never enters a key and a sharded worker cannot go past collection (raw: identical targets
    and student to a single process; main: identical tokens, mu_hat and student equal up to FP32 rounding of the
    head's batched features; `test_sharded_collection_equals_single_process`); (b) each gamma trains on its own
    GPU from the shared collection. Full scale fixes steps = passes x pairs / batch after counting the pairs
    (default 1 pass, 3 selections). Held-out measurement (`script/server/heldout_eval.py`) is section C of
    pd_diagnostics; benchmarks (`script/server/benchmarks.py`) use the hf fp32 harness of DECISIONS 91 in a
    separate environment (`requirements-eval.txt`). Time estimates in docs/SERVER.md are scaled from A100
    measurements and are not B200 measurements. Tests: `tests/test_server.py`, sharding tests in test_pipeline.py.
94. **GPU memory plan for large GPUs (user request, 6 November 2026).** B200-class GPUs (about 180 GB) left most
    memory idle with the A100-80GB settings. `chunkratio.riskkd.memory_plan(pair, gpu_gb)` sizes, from each pair's
    resident FP32 weights and KV bytes per token: generation_tokens_per_batch, generation_max_rows,
    score_tokens_per_batch, score_max_states and correction_generation_batch_size (scaled with the memory left
    after the weights; an 80 GB GPU gets exactly the measured A100 values for the 0.6B pair), selection
    generation of all 64 select prompts at once, and the number of training processes per GPU. The policy
    microbatch stays at 8192 tokens (12288 measured slightly slower on an A100); spare memory instead runs two
    gamma trainings per GPU for the 0.6B and Llama pairs (GPU utilisation about 33% while training). Opt-in
    `release_teachers` (server configs set it): after the targets, T+ and T0 are fingerprint-checked and dropped
    instead of parked in host RAM; nothing later reads them (`test_release_teachers_keeps_results`: identical
    targets, student and diagnostics). run_pair.py reads GPU memory with nvidia-smi, prints the plan, halves the
    collection budgets and resumes on a CUDA out-of-memory error, and reruns a training that ran out of memory
    alone on a GPU. The B200 figures are computed, not measured; none of this changes results beyond FP32
    rounding of the grouping. Tests: `test_memory_plan_scales_with_gpu_memory`, `test_release_teachers_in_server_configs`.
95. **B200 smoke test and memory probe (user request, 6 November 2026).** To size the server settings for two
    B200s, `script/modal/b200_smoke.py` runs, per pair on one Modal B200: the server launcher at a new `smoke` scale
    (32 train prompts, 10 steps, two gammas trained at once on the GPU, held-out check on 16 prompts; `--skip-verify`
    records the DPO-reference evidence as not checked, smoke only), then `script/server/memory_probe.py`, which
    builds batches of the planned full size from real prompts (a smoke run never fills them) and records torch and
    NVML peaks and throughput for loading, T+ generation (planned budget and 1.5x), three-role shared-prefix
    scoring (planned and 2x), a training microbatch at 8192/16384/24576 policy tokens with the teachers released,
    and the 8B selection RM. An NVML sampler covers the whole container. The probe also runs on the server itself.
96. **B200 memory measurement: budgets unchanged (user request, 6 November 2026).** The first Modal B200 run
    (nuocb0739, stopped by the workspace spend limit) measured, with the three roles resident and a 90th-percentile
    prompt: qwen3_1p7b_to_0p6b T+ generation at 491,520 tokens 151 GB NVML, 1,414 new tokens/s; at 1.5x 192 GB
    (full), 1,232 tokens/s (13% slower); scoring at 49,152 tokens 104 GB, 44.3 chunks/s; at 2x 192 GB, 45.0 chunks/s
    (+1.6%); qwen3_8b_to_1p7b weights 72.4 GB, generation at 237,568 tokens 142 GB. GPU utilisation was about 89%:
    collection is compute-bound on a B200, so the memory left over buys no speed and `memory_plan` keeps its values
    (run_pair.py plans a B200 at 179 GiB, below the probed budgets). Not measured: the Llama pair, training
    microbatches (the probe crashed on a float slice index, fixed) and the RM. Fixes: b200_smoke.py runs from the
    repo with output/ linked to the volume (configs require a relative cache_root) and sets CRPD_CODE_REVISION (the
    image has no git); memory_probe.py plans in GiB as run_pair.py does and recommends a larger budget only when the
    larger probe was more than 5% faster. Partial data: output/b200-smoke-partial/. To cut Modal cost, b200_smoke.py runs the prepare stage (downloads, tokenization, HF
    cache warm-up) in a CPU-only container that spawns the B200 container only on success, and smoke runs two
    gammas at once only where memory_plan allows two trainings per GPU (Qwen3-8B: one gamma; forcing two would
    run out of memory and rerun alone).
97. **Hub push and evaluation of pushed students (user request, 6 November 2026).** run_pair.py gains a `push` stage
    (script/server/push_hub.py): one commit per run with the exported student, a model card and
    crpd_provenance.json; private unless `--hub-public`; after the commit the Hub safetensors sha256 are compared
    with the local files and `<run>/hub.json` records repo, commit and the check. Refused: runs whose checkpoint
    selection kept the reference (the student would be rho), runs without heldout.json, and non-full scales unless
    `--hub-allow-pilot` (pilot students are not the method). benchmarks.py `--from-hub` evaluates the recorded
    commits (only verified pushes) and `--models name=repo[@revision]` adds any Hub model. Recommended push set:
    one full-scale student per pair at the gamma chosen on x10 by select RM among runs with held-out EOS >= 90%,
    plus at most one pre-declared ablation per pair; choosing among pushed checkpoints by benchmark scores would be
    test-based selection. Guide: script/server/README.md. Tests: test_push_hub_*, test_run_pair_push_guards_and_plan.
98. **Two-B200 utilisation (user request, 6 November 2026).** One full-data gamma trains on one GPU, so a single
    pair at a time left the other B200 idle for hours, and the CPU stages and the rho/NARVAL benchmarks held the
    GPUs. Changes (none alters a result; the shard union is the single-process collection for any shard count,
    `in_shard` hashes the prompt id): run_pair.py `--collect-shards K --shard-indices` (shard configs named
    `collect-shard<i>of<K>.json`); full-scale `build-targets` of all gammas in parallel; rho/NARVAL benchmarks on
    GPUs no training slot uses, during training. New `script/server/run_all.py`: a greedy list scheduler over GPU
    half-units and one CPU lane for several pairs (jobs prep, collect/i, train/g, heldout/g, bench-base, bench,
    push; priority train > heldout > collect > bench, then pair order; OOM beside another job reruns on a whole
    GPU; a failure stops only its pair; finished-job marks make reruns skip them). Not done: data-parallel training
    of one gamma over both GPUs (it would change the optimizer arithmetic). A simulation on the real job graph with
    estimated hours (A100-derived, not B200-measured) gives about 36 h for the three pairs in the order Llama,
    Qwen3-8B, Qwen3-0.6B, against about 44 h one pair after another; the bound for two fully busy GPUs is about 33.5 h.
    Tests: test_scheduler_*, test_run_all_dry_run_plans_pairs.

## Review of the server launcher (user request, 9 November 2026)

99. **Server launcher fixes (review of e0a0803; no result changes).** (a) Out-of-memory retries: run_all.py read
    "out of memory" in a job's log, but run_pair.py's traceback prints the source line of its own OOM check, so every
    failed run_pair job looked like an OOM and a failed half-GPU job (training of the 0.6B and Llama pairs,
    held-out, benchmarks) was always retried on a whole GPU. run_pair.py now reports a failed stage in one line and
    exits with `OOM_EXIT` (75) only when the stage ran out of GPU memory (else 1). benchmarks.py, which the rho/NARVAL
    job runs directly, relays lm-eval's output, checks it and exits with `OOM_EXIT` too. The scheduler retries on
    that status alone. (b) GPU slots: `run_pair.parallel` and benchmarks.py gave job i the slot i mod #slots, so
    with more jobs than slots a waiting job started beside a running one while another GPU idled (three gammas of
    the Qwen3-8B pair on two GPUs: two trainings on one B200). Each job now takes a free slot from a queue and gives
    it back when it ends. (c) x10 and x30 share the 20,480-row data folder and its `prepared.json`, so the scale
    prepared second skipped prepare and its configs named a prompt subset that was never written. The subset is now
    its own step, done when its file exists (written atomically); `prepared.json` marks only the shared data.
    Tests: test_scheduler_does_not_retry_failures_that_only_mention_memory, test_scheduler_oom_retry_and_failure_isolation
    (now on the exit status), test_run_pair_exit_status_tells_oom_from_other_failures,
    test_benchmarks_exit_status_tells_oom_from_other_failures, test_parallel_starts_each_job_on_a_free_slot,
    test_benchmarks_start_each_run_on_a_free_gpu, test_x30_prepares_its_subset_after_x10.

## Second review of the server launcher (user requests, 30 November 2026)

100. **A job that cannot start; executable Linux launcher; push (no result changes).** (a) run_all.py runs each job
    in a thread that calls `execute`. When the job could not be started (subprocess.run raises for a wrong
    `--eval-python`, or the job's log cannot be opened) the thread ended with the job still `running` and its GPU
    units taken: the scheduler never returned, and a GPU that lost one of its two units could no longer take a
    collection shard or a whole-GPU training. The exception is now caught and the job fails like any other (logged
    as `could not start: <error>`, its units returned, only its pair's later jobs cancelled). (b)
    `script/server/run_pair.sh` was stored with mode 100644, so the guides' `script/server/run_pair.sh ...` answered
    "Permission denied" in a fresh Linux clone; it is now 100755. (c) Conflict with CLAUDE.md ("Never push"): the
    user asked for a push of this branch, and an explicit user instruction takes precedence. Scope: branch
    `crpd-server-fixes` only (DECISIONS 99 and 100), no force, `main` and `crpd-hda-review` left as they are, no
    history rewritten. Status at this commit: **Not done.** origin refused the push (HTTP 403): the GitHub account
    stored on this machine has no write access to the repository. (d) Found and not changed: the ref
    `tbpo-baseline` exists neither locally nor on origin, so test_baseline_sources_unchanged,
    test_training_dispatch_is_additive and test_tbpo_q_a_tiny_forward_equivalence fail in every clone (the rest of
    the suite passes); the gamma 0.1 `within` held-out figures quoted in script/server/README.md have no record in
    DECISIONS.md, REPORT.md or reports/. Tests: test_scheduler_fails_a_job_that_cannot_start,
    test_linux_launcher_runs_directly_from_any_folder.
101. **Push done (30 November 2026).** After the user obtained write access, `crpd-server-fixes` (6db497c: DECISIONS 99
    and 100) was pushed to origin as a new branch, with no force; `main` and `crpd-hda-review` stay at e0a0803. This
    replaces the "Not done" status of 100 (c).

## Rented server run (user requests, 30 November 2026)

102. **Resume checkpoints between selections (user request: train properly on an interruptible rented server and
    resume when needed; no result changes).** Training wrote its resume checkpoint only at each RM selection. A
    full-data run has 3 selections, so an interrupted training lost up to a third of its steps. Opt-in
    `resume_interval` (steps): the same checkpoint (student, optimizer, scheduler, step, sampler and RNG states, best
    state, history) is also written every that many steps, with no selection. It is not part of the checkpoint
    identity or of the policy cache key, so it can be added, changed or dropped between reruns; it enters no
    collection or target key. Launcher: `run_pair.py --resume-interval N` (for `run_all.py`:
    `--run-pair-args "--resume-interval N"`). Each write serialises the student, its Adam states and the best state
    (about four times the student's FP32 weights) in host memory before the atomic rename. Tests:
    test_resume_interval_saves_between_selections, test_training_interrupted_between_selections_resumes_to_the_same_student
    (a run stopped between two selections ends with the student, history and selection score of an uninterrupted
    run, on the CPU smoke models), test_resume_interval_keeps_every_cache_key,
    test_resume_interval_reaches_the_run_configs. script/server/README.md: the setup now checks out
    `crpd-server-fixes` (the branch that holds DECISIONS 99-102; `crpd-hda-review` and `main` do not).
103. **First rented-server session on vast.ai (user request, 30 November 2026): smoke and resume tests done, x10 sweep
    interrupted. No full-scale training.** All times UTC, commit 054e6c1, `--pair-sources within`.
    (a) Boxes, both interruptible: Czechia datacenter, 4 x H200 NVL (143 GB), started 09:15, stopped by the provider
    after about 20 minutes (estimated from the billing) while the smoke runs were training; its restart stayed queued
    ("Required resources are currently unavailable"). Italy, 4 x H200 (143 GB, Xeon 8480+, 112 cores), started 11:12,
    stopped by the provider at about 12:48 with the sweep in training; restart queued. 90 GB of checkpoints (three
    trios and the selection RM) downloaded without a Hugging Face token.
    (b) Smoke (`--scale smoke --skip-verify`, one GPU per pair, at once): all three pairs exit 0 through collection,
    training with RM selection and the held-out check. Wall 1,462 s (Qwen3 0.6B pair), 1,754 s (Llama), 1,868 s
    (Qwen3-8B), about 12 minutes of each being downloads. Their scores are not results (10 steps, 16 prompts).
    (c) Resume, by deliberate `vastai reboot instance` with the run started from /root/onstart.sh. Reboot 1 (11:55:39,
    during collection): the run restarted at 11:55:48, skipped the smoke, both prepare jobs and the two finished Llama
    shards, and restarted the four shards in flight (they had saved nothing yet, so resuming inside a shard was not
    exercised). Reboot 2 (12:37:54, during training with `--resume-interval 25`): restarted at 12:38:07; Llama gamma
    0.05 went from step 64 back to 51 and gamma 0.1 from 66 to 51; Qwen3-8B gamma 0.05 and 0.1 from 28 to 26. The
    first replayed step has the same loss to every digit; later replayed steps differ by at most 7.7e-6 in loss.
    Not shown: that this difference is GPU non-determinism (no uninterrupted run was repeated to compare).
    (d) Measured at x10 on one H200 per job (640 train prompts, 64 select). Prepare with the weight check, Qwen3-8B:
    10.3 min; Llama with `--skip-verify` (no token for the gated reference weights on the box): 1.1 min. Collection:
    6 shards per pair, 5.8-7.6 min each, of which about 4 min is loading and fingerprinting the three FP32 models;
    candidate phases summed over the shards, Llama 15.4 GPU-min (T+ generation 8.1, cross-state scoring 5.8, rho
    generation 1.4; 1,229 states), Qwen3-8B 15.2 GPU-min (7.6, 5.6, 2.0; 1,173 states): about 1.44 GPU-seconds per
    train prompt. Training: Llama about 16 s per 128-pair step, Qwen3-8B (1.7B student) about 21-26 s; a resume
    checkpoint is 14 GB (Llama) or 20 GB (Qwen3-8B) and takes about 1-1.5 min to write. While four trainings ran,
    GPU utilisation averaged 5%, 15%, 6% and 0% over 24 s, with 210-230% CPU per training process: training is
    CPU-bound on this box. The cause is not identified (py-spy could not attach: ptrace is denied in the container).
    (e) Not done: no sweep training finished (Llama near step 60 of 150 and Qwen3-8B near step 35 when the box was
    taken; gamma 0.03 and 0.02 not started), so there is no held-out result and no gamma choice; the rho/NARVAL
    benchmark job of the 0.6B pair, started at 12:46:35, did not finish; the Llama weight check. Neither box's
    files have been copied back: they are on the stopped instances.

104. **Opt-in `cudnn_attention: false` (`run_pair.py --no-cudnn-attention`): the cause of the CPU-bound training of
    entry 103, measured on the Italy box (4 x H200, PyTorch 2.11.0+cu128, cuDNN 9.19, transformers 4.52.4), 30
    November 2026. No full-scale training.** The box came back at 14:00 UTC and the sweep resumed by itself (Llama
    from step 50, Qwen3-8B from step 25).
    (a) Measurement. A script beside the sweep (GPU 2, shared with one sweep training) loaded only rho and the
    student of the Llama pair and ran the trainer's own `sample`, `microbatches` and `batch_loss` on the sweep's
    targets (2,425 pairs, batch 128, 6 microbatches of 3-55 rows, bf16 autocast, shared prefix scoring), writing
    nothing into the sweep. Step: 23.5, 19.2, 22.4 s (student forward 7.3 s, rho forward 6.9 s, backward 7.5 s,
    sampling and optimizer under 0.05 s). The PyTorch profiler on one step (23.9 s): `aten::_cudnn_attention_forward`
    384 calls, 14.4 s of CPU (37.7 ms each); `aten::_cudnn_attention_backward` 192 calls, 7.2 s (37.8 ms each);
    all CUDA kernels together 1.75 s. With `torch.backends.cuda.enable_cudnn_sdp(False)` the same steps took 1.74,
    1.75, 1.73 s: 12.5x less.
    (b) Which forwards. 256 pairs of the same targets scored by rho with the flag on and off: in FP32 the scores are
    identical to the last bit and take the same time (4.4-4.8 s), so FP32 forwards do not take the cuDNN path
    (collection, target scoring, RM selection and the held-out check are FP32). Under bf16 autocast the first cuDNN
    pass took 11.0 s and its repeat on the same shapes 0.76 s (0.74-0.78 s without cuDNN), so the cost comes with
    shapes not seen before; training microbatches change shape every step. Not checked: why PyTorch recompiles, and
    whether its undocumented `TORCH_CUDNN_SDPA_*` environment switches avoid it.
    (c) Numbers change at bf16 rounding only. On those 512 chunk scores (mean magnitude 45.45) the two bf16 paths
    differ by 0.167 on average (largest 0.76). Against FP32 the cuDNN path differs by 0.140 on average (largest
    0.83) and PyTorch's own kernels by 0.131 (largest 0.56): the replacement is not further from FP32. Student and
    rho still share one pass type, so the margin starts at exactly zero (step-1 loss 0.693147 with either path).
    (d) Change. `chunkratio.models.attention_backend(cfg)` switches the cuDNN path off for the process when the
    config says `cudnn_attention: false`; `pipeline()` calls it before loading a model; absent or true leaves
    PyTorch untouched, so existing runs are unchanged. Validated as a boolean. `run_pair.py --no-cudnn-attention`
    writes it into the run configs (through `run_all.py --run-pair-args`). It is part of the policy key (the whole
    config is) and of no collection or target key, like batch grouping, because FP32 collection does not take the
    path. Limitation: a collection in reduced precision would take it and would share its cache across the flag.
    Editing `chunkratio/` changes the source hash of the collection keys (entry 87), so the box's x10 collection is
    redone once after this commit. Tests: 3 new; suite 197 passed, 3 failed (the missing `tbpo-baseline` ref, as
    before), 1 skipped.
    (e) Consequences. The sweep trainings of entry 103 (cuDNN path, Llama at step 100 and Qwen3-8B at step 57 of 150
    at 14:21) are dropped and all four gammas of both pairs restart with the flag, so the sweep is under one
    setting, the one a full run would use. `--resume-interval 25` is dropped for the sweep: a 14-20 GB checkpoint
    takes longer to write than 25 fast steps take to run; the README now suggests 400 for a full run. The 16-26 s
    per step of entry 103 and every training-time estimate built on it are superseded. Not done: the lm-eval
    benchmark environment (its precision and attention path were not measured); the same measurement for the Qwen3
    pairs (the sweep's own step times will show it).

105. **Third interruption (30 November 2026, about 14:28 UTC): the sweep under `--no-cudnn-attention` has not run a
    training step yet.** The Italy box was updated to commit 07bb7fb at 14:25:03 (the four cuDNN-path trainings
    stopped, their four resume checkpoints removed to free 57 GB, the driver restarted with
    `--run-pair-args=--no-cudnn-attention`; a lone flag needs the `=` form, argparse rejects it as a separate
    value). The scheduler skipped both prepare jobs and started the first collection shard of each GPU at 14:25:08;
    the provider stopped the instance about three minutes later, 28 minutes after it had come back. Restart queued
    ("Required resources are currently unavailable"). Interruptions today: after about 20 minutes (Czechia), 96
    minutes and 28 minutes (Italy). At 14:30 the on-demand 4 x H200 offers were $14.54/h (Colorado, 0.6 days
    left), $15.63/h (Texas, reliability 0.87), $17.69/h (United Kingdom, 0.2 days left), $17.76/h (Louisiana, 1.1
    days left) and $18.75/h (United Kingdom, 24 days left); the cheapest 4 x H200 interruptible offer was $17.55/h. Not done: any training step, selection or held-out check
    with the flag inside the pipeline (the 1.74 s step of entry 104 was measured by the script beside the sweep);
    the gamma sweep; the benchmark stage.

106. **On-demand box and bf16 collection (user instructions, 30 November 2026: "yes do it on bf 16", in answer to
    renting the on-demand box and testing bf16 collection before the sweep). Conflict with the FP32 rule recorded
    here.** (a) Conflict. CLAUDE.md requires chunk log-probabilities summed in FP32 or FP64, and entries 33 and 51
    keep T+/T0 scoring and collection in FP32. With the new opt-in the collection forwards run under bf16
    autocast; the softmax, log-softmax and sums are still FP32 (logits are cast first), weights stay FP32. The
    user's instruction takes precedence; the default is unchanged and FP32.
    (b) Change. `collection_autocast_dtype: bfloat16` (`run_pair.py --collection-bf16`): `pipeline()` wraps
    `collect_prefixes` and `collect_candidates` (rho and T+ generation, T+/T0/rho scoring) in bf16 autocast. Accepted
    for crpd_raw only (the correction and head stages are untouched), and only with `shared_prefix_scoring` or
    `policy_autocast_dtype`, so training rescored rho itself and the margin still starts at zero (entry 51; test:
    step-1 loss ln 2 on bf16-collected caches). Cache keys: a `collection_forward` entry with the autocast type and
    the `cudnn_attention` setting enters every collection and target key when bf16 collection is on (bf16 forwards
    take the cuDNN path of entry 104, which closes that entry's limitation); FP32 runs keep their keys. The run
    config's recorded precision says "collection forwards under bf16 autocast". Tests: 3 new; suite 200 passed, 3
    failed (the missing `tbpo-baseline` ref), 1 skipped.
    (c) Known before the run, from entry 104 on the 1B rho: the same scoring pass took 0.74-0.78 s in bf16 against
    4.4-4.8 s in FP32; bf16 scores differ from FP32 by 0.131 on average (largest 0.56) on scores of mean magnitude
    45.45. Entry 86 puts the teacher gap at tens of nats per chunk. Not measured yet: the 8B teachers' speed and
    how far the targets move; the box measures both before the sweep (next entry).
    (d) Box: vast.ai instance 63346167, United Kingdom, 4 x H200 NVL (143 GB), on-demand at $18.75/h, running since
    15:27 UTC; setup took 39 s and the 88 GB of checkpoints 81 s. The interruptible Italy box (entry 105) is still
    stopped with its restart queued.

107. **bf16 against FP32 on the 8B teachers, measured before the sweep (on-demand UK box, 4 x H200 NVL, commit
    b84729f, 30 November 2026). No full-scale training.** (a) Smoke with `--collection-bf16 --no-cudnn-attention
    --skip-verify`, one GPU per pair, 15:32:56-15:42:23 UTC: all three pairs exit 0 through collection, training,
    RM selection and the held-out check; wall 366 s (Qwen3 0.6B pair), 567 s (Qwen3-8B), 496 s (Llama), models
    already downloaded. Their scores are not results (10 steps, 16 held-out prompts).
    (b) Measurement (one GPU per pair, 15:42-15:45): the candidate chunks of each 8B pair's smoke run rescored by
    T+ and T0 with the pipeline's `sibling_logprobs`, each in FP32 and under bf16 autocast (cuDNN attention off),
    after a warm-up pass; and T+ sampling one 32-token chunk per state with `generate_batch`, twice per precision.

    | | Llama 8B pair | Qwen3 8B pair |
    |---|---:|---:|
    | States / chunks / sibling pairs | 60 / 239 / 357 | 64 / 252 / 374 |
    | Scoring, T+ (FP32 / bf16) | 9.93 s / 1.29 s (7.7x) | 10.82 s / 1.57 s (6.9x) |
    | Scoring, T0 (FP32 / bf16) | 9.91 s / 1.30 s (7.6x) | 10.82 s / 1.57 s (6.9x) |
    | T+ generation (FP32 / bf16) | 33.98 s / 7.02 s (4.8x) | 38.18 s / 8.81 s (4.3x) |
    | T+ score error, mean (max); mean score | 0.219 (1.92); 57.96 | 0.163 (1.14); 52.47 |
    | T0 score error, mean (max); mean score | 0.113 (0.56); 44.36 | 0.109 (0.37); 44.33 |
    | Teacher gap, mean (median) magnitude, FP32 | 26.27 (14.76) nats | 17.34 (10.78) nats |
    | Gap error, mean (max); share of mean gap | 0.251 (1.83); 0.95% | 0.203 (1.41); 1.17% |
    | Pair difference: mean magnitude; error mean (max) | 39.55; 0.352 (1.77) | 27.12; 0.286 (1.63) |
    | Correlation of pair differences, bf16 with FP32 | 1.0000 | 0.9999 |
    | Label p at alpha 0.03, gamma 0.05: mean distance from 0.5 | 0.0148 | 0.0102 |
    | Label error, mean (max) | 0.0001 (0.0006) | 0.0001 (0.0006) |
    | Pairs whose preferred side flips | 1 of 357 | 1 of 374 |

    (c) Reading. bf16 moves the teacher gap by about 1% of its mean size and the soft labels by 0.0001 on average,
    against labels that sit 0.010-0.015 from 0.5; one pair in about 360 changes its preferred side. Limits: one
    smoke-scale sample per pair (60-64 states), the errors are of scoring fixed chunks; a bf16 collection also
    samples different chunks, which this does not measure. The sweep goes ahead in bf16 on the user's instruction.

108. **x10 gamma sweep of the two 8B pairs, finished (on-demand UK box, 4 x H200 NVL, commit b84729f, 30 November
    2026, `--collection-bf16 --no-cudnn-attention --pair-sources within`, alpha 0.03). Pilot scale: 640 train
    prompts, 150 steps, 64 select and 64 held-out prompts, one seed. No full-scale training.**
    (a) Run. 15:45:17-16:42:12 UTC, both `run_all.py` invocations exit 0 (Llama 2,400 s with `--skip-verify`,
    Qwen3-8B 3,415 s including a 4.4 min weight check). Gammas 0.2 and 0.3 were added afterwards (16:44:33-17:06:17,
    training and held-out check only, on the sweep's collection): post hoc, outside the pre-declared grid, chosen
    after seeing that 0.1 scored best. To make room the eight finished sweep trainings' resume checkpoints (185 GB)
    were deleted on the box first; their students, diagnostics and the collection remain.
    (b) Results. Select RM is the FsfairX reward of the exported student on the 64 select prompts; held-out is
    student minus rho on 64 test prompts with a bootstrap 95% interval; EOS, length (tokens) and 4-gram repetition
    are the student's on the held-out prompts.

    | Llama 8B -> 1B, gamma | Select RM | Held-out RM difference | Wins/losses | EOS | Length | Repetition |
    |---|---:|---:|---:|---:|---:|---:|
    | rho | -4.078 | | | 0.984 | 245 | 0.128 |
    | 0.02 | -3.850 | +0.219 [-0.191, +0.651] | 26/24 | 0.984 | 276 | 0.148 |
    | 0.03 | -3.893 | +0.278 [-0.173, +0.757] | 26/28 | 0.938 | 291 | 0.149 |
    | 0.05 | -4.081 | +0.104 [-0.429, +0.629] | 35/25 | 0.938 | 298 | 0.169 |
    | 0.1 | -3.771 | +0.166 [-0.333, +0.693] | 31/30 | 0.938 | 315 | 0.182 |
    | 0.2 (post hoc) | -3.706 | +0.343 [-0.168, +0.859] | 35/29 | 0.969 | 296 | 0.164 |
    | 0.3 (post hoc) | -3.411 | +0.418 [-0.115, +0.944] | 37/27 | 0.969 | 318 | 0.165 |

    | Qwen3 8B -> 1.7B, gamma | Select RM | Held-out RM difference | Wins/losses | EOS | Length | Repetition |
    |---|---:|---:|---:|---:|---:|---:|
    | rho | -2.583 | | | 0.969 | 257 | 0.131 |
    | 0.02 | -2.410 | +0.461 [-0.009, +0.936] | 34/14 | 0.969 | 254 | 0.136 |
    | 0.03 | -2.349 | +0.594 [+0.077, +1.099] | 35/15 | 0.969 | 250 | 0.130 |
    | 0.05 | -2.180 | +0.817 [+0.339, +1.355] | 34/17 | 0.984 | 257 | 0.126 |
    | 0.1 | -2.002 | +1.086 [+0.577, +1.651] | 42/13 | 1.000 | 272 | 0.122 |
    | 0.2 (post hoc) | -1.691 | +1.252 [+0.642, +1.879] | 44/13 | 0.953 | 300 | 0.126 |
    | 0.3 (post hoc) | -1.740 | +1.189 [+0.589, +1.814] | 45/13 | 0.984 | 303 | 0.132 |

    (c) Gamma by the pre-declared rule (best select RM among runs with held-out EOS of at least 90%), on the
    pre-declared grid: 0.1 for both pairs. With the post hoc values the same rule gives 0.3 for Llama (the largest
    value tried) and 0.2 for Qwen3-8B. Reading: for Qwen3-8B the held-out gain is significant from gamma 0.03 up
    and levels off between 0.2 and 0.3; for Llama no gamma has a held-out interval that excludes zero, and every
    gamma lengthens responses (245 to 276-318 tokens) and raises repetition (0.128 to 0.148-0.182). Not shown: how
    gamma interacts with the number of steps (a full run has about 11 times as many), which entry 86 found to matter
    at gamma 1; one seed.
    (d) Measured times (per job, one H200 NVL). Collection, 6 shards per pair: 2.6-3.5 min each (Llama 18.2
    GPU-min, Qwen3-8B 19.1), of which the candidate phases are 3.14 GPU-min (Llama: T+ generation 1.84, scoring
    0.84, rho generation 0.46; 1,231 states) and 3.63 GPU-min (Qwen3-8B: 1.91, 0.92, 0.80; 1,180 states), against
    15.4 and 15.2 GPU-min in FP32 on the Italy box (entry 103; a different host). Training job: 11.7-12.4 min
    (Llama) and 17.4-17.7 min (Qwen3-8B); inside it 150 steps and two RM selections take 460-468 s and 747-756 s,
    a selection about 83 s and 118 s, so a step is about 1.9-2.05 s and 3.4 s including the final checkpoint
    (1.67-1.71 s per Llama step measured mid-training, GPUs at 97-100%). Held-out check: 5.6-5.9 and 6.9-7.4 min,
    two per GPU.
    (e) Benchmark stage, first run on a rented box: the evaluation environment (lm-eval 0.4.9.2, transformers
    4.56.2, torch 2.11) installed and `benchmarks.py --pair qwen3_1p7b_to_0p6b` scored rho and NARVAL in 233 s,
    exit 0: Winogrande 57.85 (rho) and 58.72 (NARVAL), TruthfulQA-MC2 45.91 and 45.15. Not done: benchmarks of any
    CRPD student; the push stage.
    (f) Copies: logs, configs, diagnostics and held-out reports of the smoke, sweep and post hoc runs are in
    `output/vast-2026-11-30-uk/` (ignored by git). The students stay on the box.
109. **Second push of `crpd-server-fixes` (user instruction, 1 December 2026: "also push 90 local commits").**
    The branch was nine commits ahead of origin (054e6c1..4796bed, entries 102-108), so the instruction is read as
    those nine; there are no ninety. Conflict with CLAUDE.md ("Never push"): an explicit user instruction takes
    precedence, as in 100 (c). Scope: branch `crpd-server-fixes` only, those nine commits and this entry, a
    fast-forward from d78c8eb with no force; `main` and `crpd-hda-review` stay at e0a0803; no history rewritten.
    Done 1 December 2026, 06:17 UTC: origin/crpd-server-fixes d78c8eb -> 76ed463. (The first version of this entry
    gave the date as 30 November; corrected in a follow-up commit, nothing rewritten.)

## Full-scale run on a rented server (user instructions, 1 December 2026)

110. **Full run of the three pairs, parameters fixed before collection (user instructions: "I want full run but with
    original parameters", then, to the offered option A "Thang's gamma values with bf16 collection": "yes do A,
    exactly thang's parameters gamma").**
    (a) Conflicts with CLAUDE.md, where explicit user instructions take precedence: "No full-scale training here"
    (the training runs on a rented server through `script/server/run_all.py`, not on this machine), and the FP32
    scoring rule (bf16 collection forwards as in entry 106; softmax, log-softmax and sums stay FP32).
    (b) Parameters: the full-run command of script/server/README.md on origin/main (e0a0803). Scale `full` (every
    eligible train and head_val prompt, the 64 select prompts), `--pair-sources within`, alpha 0.03, gamma 0.05
    (Llama-3.1-8B -> 3.2-1B), 0.05 (Qwen3-8B -> 1.7B) and 0.1 (Qwen3-1.7B -> 0.6B), one pass, 3 selections, batch
    128, 6 collection shards per pair, the launcher's other defaults. One gamma per pair and no ablation value. The
    user chose these values after seeing the x10 sweep of entry 108, in which 0.05 was the weakest value for Llama
    on select RM and 0.1 scored higher for both 8B pairs; the sweep does not change the choice.
    (c) Departures from that command. `--run-pair-args "--no-cudnn-attention --collection-bf16 --resume-interval
    400"` (entries 104, 106, 102). Four GPUs instead of two, as two schedulers with two GPUs each (GPUs 0,1: the
    Llama pair with `--skip-verify`; GPUs 2,3: the Qwen3-8B pair, then the Qwen3-0.6B pair): the box has no Hugging
    Face token for the gated Meta reference weights, and run_all.py passes `--skip-verify` to every pair it
    schedules, so only the Llama pair goes without its weight check. Its configs record the reference evidence as
    "not checked (smoke run, --skip-verify)" although this is a full run. No `--hub-namespace`: nothing is pushed to
    the Hub (no token on the box; the question about logging in was not answered).
    (d) Box: vast.ai on-demand instance 63455107 (Louisiana; 4 x H200 NVL of 143 GB, 256 cores, 1.5 TB RAM, 600 GB
    disk, $16.83 per hour), rented 06:33 UTC, commit d214b94 as on GitHub, torch 2.11.0+cu128, cuDNN 9.19,
    transformers 4.52.4; evaluation environment lm-eval 0.4.9.2 with transformers 4.56.2. The UK box of entries
    106-108 could not be restarted (its GPUs were rented out) and stays stopped with the x10 students on it. The
    Czechia and Italy instances of entry 103 were destroyed on the user's instruction ("also remove unused boxes as
    well"); their files, which were never copied back, are gone.
    (e) Order on the box, driver started 06:39:37 UTC: a smoke test of the three pairs with the same flags (10
    steps, scores mean nothing), then the full run if all three exit 0; every part is rerun-safe and the full run
    is retried once.
    (f) Estimates before the run, not measurements: 55-60 thousand train prompts and 1,600-1,800 optimizer steps
    per pair (from 2,436 and 2,317 pairs for 640 prompts at x10), 5-7 hours in all.
    Status at this commit: **started, no result.**
111. **`eligible_prompts` read the vocabulary size once per prompt (found at the start of the full run of entry
    110; no result changes).** `len(tokenizer)` of a fast tokenizer builds the whole vocabulary in the tokenizers
    library (0.21.4: 12.6 ms for the Llama-3.1 tokenizer and 14.8 ms for Qwen3, measured on the box), and the
    out-of-vocabulary check called it for every prompt. With the 58,132 prompts of the full subset every process
    spent 12-14 minutes on one CPU core, its GPU loaded and idle, before its first forward. Observed: the first
    collection workers ran 10 minutes with all four GPUs at 0%. py-spy cannot attach in the container, so the
    steps were timed in a separate process: reading and preparing the prompts takes 13 s, the 58,132 calls the
    rest. A full run starts about 21 such processes (6 collection shards and one training per pair), about 5
    GPU-hours. At x10 (864 prompts) the loop cost about 12 s per process. Fix: read the size once before the loop.
    The check is unchanged; `cache_revision()` changes as for any source edit, so the full run was stopped and
    restarted on this commit before anything had been collected (first start 06:47:09 UTC). The box then runs a
    commit that is local only until the branch is pushed again. Test:
    test_eligible_prompts_reads_the_vocabulary_size_once (watched failing: 5 reads for 5 prompts). Suite: 201
    passed, 1 skipped, and the 3 known failures for the missing `tbpo-baseline` ref.

112. **Hub push added to the full run of entry 110 (user instructions, 1 December 2026: "also do we have script to
    upload to HF vukien2301", then "on the .env we have the token").** Entry 110 said no Hub push because the box
    had no Hugging Face token. The user pointed to their own token file; its write token for the account
    `vukien2301` was copied to the box alone (one file, mode 600, not a login) and is passed only to the push
    commands. Each student goes to a private repo `vukien2301/crpd-<pair>-full-<run>`; none of the three target
    repos existed before (checked), so nothing is overwritten. The push is not a second code path: when a
    scheduler has ended with exit 0, its own `run_all.py` command is rerun with `--hub-namespace vukien2301`.
    The hub flags are only part of the push job's command, so the finished jobs keep their marks: checked on the
    box with `--dry-run` against the 11 marks written so far (all match; `--dry-run` assumes 179 GB per GPU, so
    the check passes the box's own 140.4 GB). A scheduler that ended with an error is not pushed automatically.
    The token file is deleted from the box after both schedulers are pushed. Commit e8445b8, which the box runs,
    was pushed to `origin/crpd-server-fixes` on the user's "yes push it" (entry 111 called it local only).
    Status at 08:41 UTC: 4 of 6 collection shards done for each 8B pair, no training started. No result yet.

113. **Full run of the three pairs, finished (entries 110-112; rented 4 x H200 NVL box, commit e8445b8, 1 December
    2026 UTC).** All jobs of both schedulers ended with exit 0 on the first attempt (no retry, no interruption).
    Parameters as fixed in entry 110: `crpd_raw`, alpha 0.03, the README gammas, pair sources "within", one pass,
    3 selections, bf16 collection, PyTorch's own attention kernels. The Llama pair ran with `--skip-verify`, so
    its reference weights are recorded as not checked.

    | Pair (gamma) | Pairs / steps | Selected step | Held-out RM, student - rho (64 test prompts) | Wins / losses | EOS rate (rho) | Length (rho) | 4-gram repetition (rho) |
    |---|---|---:|---|---|---|---|---|
    | Llama-3.1-8B -> 3.2-1B (0.05) | 207,302 / 1,620 | 1,620 | +0.18 [-0.34, +0.70] | 33 / 24 | 0.94 (0.98) | 292 (245) | 0.173 (0.128) |
    | Qwen3-8B -> 1.7B (0.05) | 199,868 / 1,562 | 1,562 | +0.92 [+0.36, +1.54] | 37 / 13 | 1.00 (0.97) | 277 (257) | 0.136 (0.131) |
    | Qwen3-1.7B -> 0.6B (0.1) | 206,614 / 1,615 | 1,078 | +0.28 [-0.29, +0.88] | 27 / 32 | 0.94 (0.98) | 308 (247) | 0.199 (0.150) |

    Only the Qwen3-8B pair has a held-out interval that excludes zero; at equal length (OLS) its difference is
    +0.96, and on the 62 prompts where both models stopped it is +0.75 (35 wins, 13 losses). The Llama and 0.6B
    students answer longer, stop less often and repeat more than rho. The 0.6B result does not reproduce the
    figure quoted in script/server/README.md for gamma 0.1 (+0.64 [0.13, 1.18], 41 wins / 21 losses); this run
    differs from that one at least in bf16 collection, and the cause was not examined.

    | Pair | Winogrande 5-shot: rho / NARVAL / student | TruthfulQA-MC2: rho / NARVAL / student | Student - rho on TruthfulQA |
    |---|---|---|---|
    | Llama-3.1-8B -> 3.2-1B | 62.90 / 62.75 / 63.38 | 43.75 / 50.45 / 43.34 | -0.41 [-0.79, -0.07] |
    | Qwen3-8B -> 1.7B | 64.17 / 64.72 / 64.09 | 49.55 / 56.95 / 49.80 | +0.25 [+0.02, +0.48] |
    | Qwen3-1.7B -> 0.6B | 57.85 / 58.72 / 57.93 | 45.91 / 45.15 / 46.16 | +0.25 [-0.12, +0.58] |

    No Winogrande difference between a student and rho is significant (p 0.44, 1.00, 1.00). On TruthfulQA the
    two 8B-pair students stay about 7 points below NARVAL (-7.11 and -7.16). Selection on the 64 select prompts,
    selected checkpoint against rho: Llama +0.42 [-0.006, +0.85], Qwen3-8B +0.73 [+0.31, +1.14], 0.6B +0.44
    [-0.21, +1.09]. The training loss stayed at ln 2 to four digits in all three runs (weighted excess BCE after
    training 0.0004, 0.00005, 0.0001).

    Times (UTC): box rented 06:33, smoke test of the three pairs 06:39-06:47, run restarted on e8445b8 at 07:00:56
    (entry 111), all jobs finished 14:24:02, box stopped 14:33:25. Collection: 34 min per shard for Llama and 44
    min for Qwen3-8B (two shards at a time, 1.7 h and 2.2 h in all), 26 min for the 0.6B pair (one GPU, 2.6 h).
    Training job: 160 min (Llama), 241 min (Qwen3-8B), 150 min (0.6B), of which optimizer steps and selections
    54, 91 and 74 min. Held-out 2.6-5.0 min and the benchmarks 1.2-6.4 min per job.

    The longest single stage was not planned for: the post-training diagnostics (`pair_diagnostics` and the
    candidate masses, which rescore every collected candidate with the student) took 5,983 s, 8,607 s and 4,280 s,
    5.2 GPU-hours and more than the optimizer steps of all three pairs together (3.6 h). At x10 the same stage
    took 73 s and 103 s (entry 108), so it grew 82-fold for 63 times the pairs. It prints no progress and sat on
    the critical path, which is why the run ended at 14:24 and not near 11:30 as estimated at the start. One GPU
    of the Llama scheduler was idle from 08:47 on, the price of the two schedulers of entry 110. The box cost
    about $135 at its listed $16.83 per hour for 8.0 h (not read from the invoice).

    Students pushed by the launcher's own push stage (entry 112), private, sha256 of the weights verified:
    `vukien2301/crpd-llama31_8b_to_llama32_1b-full-crpd_raw-alpha0p03-gamma0p05-within@3e8cbc186f91`,
    `vukien2301/crpd-qwen3_8b_to_1p7b-full-crpd_raw-alpha0p03-gamma0p05-within@f389019cf376`,
    `vukien2301/crpd-qwen3_1p7b_to_0p6b-full-crpd_raw-alpha0p03-gamma0p1-within@8d1401db5e5e`. The token file was
    removed from the box by the push script. Logs, configs, diagnostics, held-out and benchmark files were
    copied to `output/vast-2026-12-01-louisiana/` (not versioned). Not copied: the collection caches and resume
    checkpoints (67 GB; the link to this machine gave 0.3 MB/s), which exist only on the stopped box.
    Not done: MT-Bench, AlpacaEval, more seeds, a second gamma, the Llama reference-weight check.
