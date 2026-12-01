# Published comparison index

## Phase 11: Packaging, Distribution & `ncm doctor` (complete)

Phase 11 ([docs/PHASE11.md](../PHASE11.md)) is complete and verified on both Linux/CUDA (RTX 3060 Ti) and Apple Silicon/Metal (M1 Ultra) with zero new external crates and unchanged `FP32` defaults.

| Report | Scope | Status and highlights |
| --- | --- | --- |
| [Phase 11 dual-platform report (CUDA & Metal)](2026-11-24-phase11/README.md) | `ncm --version`, `ncm doctor [--self-test] [--json]`, global `NCM_MODELS_DIR` / XDG & macOS user data directory resolution, `tools/setup-mlx-native.sh`, relocatable `tools/package.sh` bundles, `tools/install.sh`, and `tools/render_homebrew_formula.py` | **PASSED on CUDA and Metal (2/2 receipts).** Linux/CUDA bundle (`16.5 MB`, `$ORIGIN/../lib` RUNPATH) & self-contained Apple Silicon Metal bundle (`66.9 MB`, `@executable_path/../lib`, zero `/Users/` paths, stripped-env verified) both pass `tools/install.sh`, `ncm doctor --self-test` (**128.15 ms** CUDA / **24.94 ms** Metal across FP32, BF16 fused attention/SDPA & Q8), all 3 `models_dir` modes, live WMT14 FP16 inference from `/tmp`, and `ruby -c` Homebrew formula validation. |

## Phase 10: Pure-Rust `ncm pull`, Fused Attention, & Multi-Profile Hot-Swappable LoRA (complete)

Phase 10 ([docs/PHASE10.md](../PHASE10.md)) is complete and verified on both Linux/CUDA (RTX 3060 Ti) and Apple Silicon/Metal (M1 Ultra) with zero new external crates and 100% byte-identical `FP32` defaults across all 9 profiles on both GPUs.

| Report | Scope | Status and highlights |
| --- | --- | --- |
| [Phase 10 dual-platform report (CUDA & Metal)](2026-11-24-phase10/README.md) | Milestones **10A** (pure-Rust zero-Python `ncm pull` + canonical tokenizer builders), **10B** (CUDA SM80+ Tensor-Core FlashAttention-2 & Metal Fast SDPA), and **10C** (multi-profile LoRA for TinyStories/WMT14/XSum/LM1B + verified unmerged `ncm-lora-adapter-v1` + hot-swappable multi-adapter `ncm serve`) | **PASSED on CUDA and Metal (6/6 receipts).** **10A:** **1,450/1,450** bit-exact tensors with `PATH=/nonexistent` on Linux/CUDA & live HTTPS `curl`-only pulls on Metal with byte-identical inference across all 5 model families and 4 canonical tokenizers. **10B:** `xsum` b=8 `bf16` **1.070× (`-36.0 MiB` VRAM)** on CUDA & `xsum` b=1 `bf16` **1.056× (`-63.1 MiB` MLX peak)** on Metal with **9/9 FP32 byte-equivalence**. **10C:** rank-8 unmerged adapters (`4.53 MiB`, **121.7×–240.0×** smaller) converge across all 4 upstream profiles on both GPUs; live `ncm serve` hot-swaps adapters over **1 shared `Q8` base** (`/api/ps` = `1`, `load_ns = 0`, bit-exact base restoration at `44.77 ms` CUDA / `81.72 ms` Metal). |

## Phase 8 & Phase 9: native low-precision kernels, `ncm quantize` sidecars, & `ncm-train` v2 (complete)

Phase 8 & Phase 9 ([docs/PHASE8.md](../PHASE8.md)) are complete and verified on both Linux/CUDA (RTX 3060 Ti) and Apple Silicon/Metal (M1 Ultra). Strict `FP32` defaults remain 100% byte-identical across all 9 profiles on both GPUs.

| Report | Scope | Status and highlights |
| --- | --- | --- |
| [Phase 8 & Phase 9 dual-platform report (CUDA & Metal)](2026-11-23-phase8-phase9/README.md) | Milestones **8A** (native low-precision kernels & fixed-matrix resampling + CUDA graph evaluation vs upstream Python `094f25ca`), **8B** (`ncm quantize` verified `Q8`/`Q4` sidecars), **9A** (upstream TinyStories `--init-from` + native Rust LoRA with export merge), and **9B** (`--train-precision bf16`, `--grad-accum`, `.jsonl` datasets & `--val-data`/`--eval-every`) | **PASSED on CUDA and Metal (8/8 receipts).** **8A:** `1.33×–1.77×` CUDA & `1.22×–1.72×` Metal faster low-precision inference; eager Rust CUDA `bf16` beats Python `094f25ca` `torch.compile`+CUDA graphs (`27.45` vs `31.28 ms`) at `2.55×` less VRAM. **8B:** `ncm quantize` speeds cold `Q8`/`Q4` loads by **`4.79×–9.23×` CUDA / `2.50×–4.75×` Metal** (`3.06×–5.45×` smaller) with 100% byte-identical output & 4/4 fail-closed tamper checks. **9A/9B:** 123M `tinystories-15k-ema-v1` LoRA r=8 (0.96% trainable) matches to 4 decimals across CUDA & Metal (`6.5286 → 3.4522` at `542`/`352 ms/step`); `bf16` + `grad_accum=2` + JSONL `--val-data` matches FP32 within `< 1e-3` (`1.05×` faster & `~576 MiB` lower peak VRAM on CUDA). |

## Phase 7: weight quantization (`Q8`/`Q4`), Serving v2, & native Rust training (complete)

Phase 7 (`v0.4.0` released, [docs/PHASE7.md](../PHASE7.md)) is complete and verified on both Linux/CUDA (RTX 3060 Ti) and Apple Silicon/Metal (M1 Ultra).

| Report | Scope | Status and highlights |
| --- | --- | --- |
| [Upstream qualification (`094f25ca` / `e34c3fab`, CUDA & Metal)](2026-11-23-upstream-qualification/README.md) | Dual-platform parity, FP16 range guard, legacy compatibility, and `fp32`/`bf16`/`q8`/`q4` performance for TinyStories 15k EMA (`e34c3fab`) & `HazyResearch/ncm@094f25ca` | **PASSED on CUDA and Metal; pins advanced in `upstream.toml`.** `0/2,564` code diffs & `0/512` ID diffs on both GPUs; `fp16` explicitly rejected (`max_abs=4.37e10`); legacy `tinystories-phase4-v1` preserved; Rust CUDA `fp32` **41.14 ms / 492.9 MiB** & `bf16` **42.81 ms / 253.6 MiB** vs upstream Python `094f25ca` eager `fp32` 43.22 ms / 644.9 MiB & fast `bf16` 50.57 ms / 647.9 MiB; M1 Ultra `fp32` **90.40 ms** (`q4` **226.7 MiB** MLX peak / **94.2 MiB** RSS). |
| [Upstream triage (2026-11-23)](2026-11-23-upstream-triage/README.md) | Metadata & diff audit of `HazyResearch/ncm` (`c7027427 → 094f25ca`, +14 commits) and `hazyresearch/ncm-checkpoints` (`d342ce8a → e34c3fab`) | OWT still unreleased (`owt/TODO.md`); Sudoku/XSum/WMT14/LM1B checkpoints unchanged; TinyStories updated to 15k EMA release with trimmed inference `config.yaml`; upstream Python added prefix KV cache, resize matmul, Triton FP64 penalized argmax, BF16 default, and CUDA graphs. Qualified in the report above. |
| [Phase 7 quantization, Serving v2 & training report (CUDA & Metal)](2026-11-23-phase7/README.md) | Dual-platform `Q8`/`Q4` weight quantization across all 7 profiles + `lm1b-large` b=16, 8-client dynamic micro-batching (`--max-batch 8` vs `1`) + `ncm run`/`ncm pull`/`/api/ps`, and native Rust `ncm train` (RVQ/EMA codec + frozen-codec generator + `--init-from` fine-tuning + inference/serve roundtrip) | `lm1b-large` b=1 VRAM **-68.1% (`q8`) / -79.1% (`q4`, 673 MiB)** CUDA & **-66.9% / -77.2%** MLX (**b=16 in 975 MiB CUDA**); concurrent serving **2.21× CUDA / 1.85× Metal** on `wmt14` & **1.64× / 1.97×** on `lm1b-large` Q8; native Rust training matches to 4 decimal places across CUDA & Metal with **100% (8/8)** roundtrip recovery through `ncm sample` and `ncm serve`. |

## Phase 6: opt-in half precision (`BF16`/`FP16`) & OpenAI/Ollama local serving (complete)

Phase 6 (`v0.3.0` candidate, [docs/PHASE6.md](../PHASE6.md)) is complete and verified on both Linux/CUDA (RTX 3060 Ti) and Apple Silicon/Metal (M1 Ultra).

| Report | Scope | Status and highlights |
| --- | --- | --- |
| [Phase 6 precision & serving report (CUDA & Metal)](2026-11-22-phase6-precision-serving/README.md) | Dual-platform FP32 vs BF16 vs FP16 quality, warm latency, VRAM/MLX peak & RSS across all 7 profiles + `lm1b-large` batch 16, plus live OpenAI & Ollama HTTP/SSE/NDJSON serving verification | CUDA VRAM **-40.7% to -48.5%**, up to **1.47× faster** (`lm1b-large` b=16 in **1,955.1 MiB** on 8 GiB GPU); Metal MLX peak **-36.4% to -47.3%**, RSS up to **-90.2%**; live OpenAI + Ollama serving passed on both GPUs (`52.5 ms` CUDA / `101.4 ms` Metal warm XSum SSE). |

## Phase 5: lean inference release and targeted optimization (complete)

`v0.1.0` was tagged and published at `de2975a` (source-only); Step 2 stage profiling and Step 3
model-load SHA-256 / streaming RSS optimization (`ee8769f`) are complete and verified on both CUDA
and Metal. See the [Phase 5 final audit](2026-11-20-phase5-audit/phase5-final-audit-v1.md), the
[cross-phase gap audit](2026-11-20-phase5-audit/cross-phase-gap-audit-v1.md), and the
[current context map](../../repostate/context-map.md). Historical Step 1 interim reports below retain
their original point-in-time status notes.

| Report | Scope | Status and limits |
| --- | --- | --- |
| [Phase 5 Final Audit](2026-11-20-phase5-audit/phase5-final-audit-v1.md) & [Cross-Phase Gap Audit](2026-11-20-phase5-audit/cross-phase-gap-audit-v1.md) | Requirement-to-evidence audit for Phase 5 Steps 1–4 plus cross-phase implementation, quality, and Rust-vs-Python performance/memory ledger | Phase 5 complete on CUDA and Metal; `v0.2.0` tag awaits user confirmation. |
| [Phase 5 Step 3 model-load & streaming RSS optimization (CUDA & Metal)](2026-11-20-phase5-optimization/README.md) | Alternating 3-process before/after load latency, host HWM/RSS, warm latency across all 7 profiles on CUDA & Metal, plus direct Metal LM1B vs Python MLX head-to-head and 9-profile byte equivalence | **1.71×–2.37×** CUDA / **1.82×–4.65×** Metal faster model load; up to **-2.8 GiB** CUDA HWM and **-45–49% Metal RSS** (~2× lower than Python MLX); 9/9 byte-identical. |
| [Phase 5 Step 2 stage profiling (CUDA & Metal)](2026-11-20-phase5-profile/README.md) | Model load, per-level generator, sampling/penalties, codec decode, host readback, RSS and device peaks across all 7 profiles at batch 1 and max batch on RTX 3060 Ti and M1 Ultra | Step 2 complete; ranked bottleneck table published and used to select Step 3 target. |
| [Apple Silicon / Metal Step 1 CLI](2026-11-19-phase5-cli/mlx-step1-cli-v1.md), [macOS fresh-clone setup](2026-11-19-phase5-cli/macos-guide-fresh-clone-v1.md) | `./tools/check.sh --mlx`, 9-profile baseline/alias/unified routing, flag boundaries, LM1B sidecar/`--top-p-fp32`, corpus encode/decode, Metal `--text`/`--decode`, fresh-clone macOS guide replay | Step 1 Metal checks and fresh-clone setup pass; `v0.1.0` tag awaits user confirmation; Steps 2–4 next. |
| [WMT14 CFG surface audit](2026-11-19-phase5-cli/wmt14-cfg-policy-audit-v1.md) | Unqualified WMT14 scale routing and release policy | Decision pending; no inference or policy change. |
| [CPU lifecycle mismatch investigation](2026-11-19-phase5-cli/linux-lifecycle-env-investigation-v1.md) | Fake supervised child environment observation | Intermittent mismatch reproduced; fail-closed behavior unchanged, cause not proved. |
| [CUDA CLI routing](2026-11-19-phase5-cli/cuda-routing-screen-v2.md), [current CLI and XSum flags](2026-11-19-phase5-cli/cuda-current-routing-v1.md), [TinyStories five seeds](2026-11-19-phase5-cli/cuda-tinystories-five-seed-routing-v1.md), [TinyStories quality retest](2026-11-19-phase5-cli/cuda-tinystories-quality-retest-v1.md) | Fixed-profile routing, experimental XSum flags and five-seed TinyStories CUDA quality retest | TinyStories quality passes its scoped retest; performance, other quality and Metal gates remain open. |
| [Decode (including retained WMT14, XSum, TinyStories and LM1B outputs)](2026-11-19-phase5-cli/cuda-decode-screen-v1.md), [text input](2026-11-19-phase5-cli/cuda-text-input-v1.md), [overlength CUDA text](2026-11-19-phase5-cli/cuda-text-truncation-v1.md), [LM1B empty text](2026-11-19-phase5-cli/cuda-lm1b-empty-text-v1.md), [LM1B CLI cohort routing](2026-11-19-phase5-cli/cuda-lm1b-cli-cohort-v1.md), [LM1B-small quality](2026-11-19-phase5-cli/cuda-lm1b-small-quality-retest-v1.md), [LM1B-medium quality](2026-11-19-phase5-cli/cuda-lm1b-medium-quality-retest-v1.md), [LM1B-large quality](2026-11-19-phase5-cli/cuda-lm1b-large-quality-retest-v1.md), [WMT14 base quality](2026-11-19-phase5-cli/cuda-wmt14-quality-retest-v1.md), [XSum top-1 quality](2026-11-19-phase5-cli/cuda-xsum-quality-retest-v1.md) | Retained-output decoding, corpus encoding, CUDA WMT14 and XSum full-corpus retests | WMT14 base, XSum top-1 and all LM1B sizes pass scoped nonblind CUDA retests; performance and Metal checks remain. |
| [Linux fresh-clone setup](2026-11-19-phase5-cli/linux-guide-integrated-replay-v1.md), [fresh-clone check fix](2026-11-19-phase5-cli/linux-fresh-reports-fix-v1.md), [resumed nine-profile replay](2026-11-19-phase5-cli/linux-guide-resumed-v2.md), [single-commit Linux replay](2026-11-19-phase5-cli/linux-guide-single-commit-v3.md), [export investigation](2026-11-19-phase5-cli/linux-export-repro-v1.md), [Sudoku re-export CUDA screen](2026-11-19-phase5-cli/cuda-sudoku-reexports-v1.md), [Sudoku CUDA corpus comparison](2026-11-19-phase5-cli/cuda-sudoku-reexport-corpus-v1.md), [Sudoku CLI corpus regression](2026-11-19-phase5-cli/cuda-sudoku-baseline-corpus-v1.md) | Fresh downloads/exports, tokenizer setup, synthetic examples and full-corpus Sudoku comparisons | Sudoku re-export qualification and complete Mac guide verification remain open. |
| [TinyStories current Python/Rust timing](2026-11-19-phase5-cli/cuda-tinystories-performance-retest-v1.md), [XSum](2026-11-19-phase5-cli/cuda-xsum-performance-retest-v1.md), [WMT14](2026-11-19-phase5-cli/cuda-wmt14-performance-retest-v1.md), [LM1B](2026-11-19-phase5-cli/cuda-lm1b-performance-retest-v1.md) | Three alternating processes, 5 warmups and 30 measured trials; profile-specific batches | Shared desktop, sampled GPU memory, model probes rather than CLI; not full release gate. |
| [CUDA text/decode cold screens](2026-11-19-phase5-cli/cuda-text-cold-performance-v1.md), [LM1B sidecar/text cold screens](2026-11-19-phase5-cli/cuda-lm1b-text-cold-performance-v1.md), [host tokenizer-stage diagnostic](2026-11-19-phase5-cli/linux-text-tokenizer-stage-v1.md) | Old/current ID and current text/decode requests; host tokenizer construction/encode/decode probe | One row/profile; setup is a plausible contributor, not proven causation; not release gate. |
| [CUDA cold Sudoku](2026-11-19-phase5-cli/cuda-sudoku-cold-screen-v1.md), [Sudoku re-export cold comparison](2026-11-19-phase5-cli/cuda-sudoku-reexport-cold-v1.md), [TinyStories](2026-11-19-phase5-cli/cuda-tinystories-cold-screen-v1.md), [XSum/WMT14](2026-11-19-phase5-cli/cuda-xsum-wmt14-cold-screen-v1.md), [LM1B small](2026-11-19-phase5-cli/cuda-lm1b-cold-screen-v1.md), [LM1B medium/large](2026-11-19-phase5-cli/cuda-lm1b-medium-large-cold-screen-v1.md) | Rust baseline/candidate fresh-process startup, loading and one request per profile | Exploratory active-desktop screens; no native device peak, Python comparison, quality or release performance gate. |

The [compact cold-screen aggregates](2026-11-19-phase5-cli/cuda-cold-aggregates-v1.json) reproduce
selected statistics from the seven retained raw result files. They are not a complete result bundle:
raw captures remain local and ignored, not durably published. For each profile, the stored raw-result
and GPU-CSV hashes identify `reports/phase5-cli-cold-<profile>-v1/` (Sudoku-easy uses `-v4/`). The
aggregates were checked against those hashes and independently recomputed from 90 non-warmup rows per
condition: median, nearest-rank p95, median absolute deviation, and median/maximum process peak RSS.
All 210 warmup/measured output hashes per screen agreed. To recheck the retained local captures,
with trusted stable input directories:

```sh
setpriv --inh-caps=-all python3 tools/bench/audit_phase5_cold_aggregates.py \
  --aggregate docs/results/2026-11-19-phase5-cli/cuda-cold-aggregates-v1.json \
  --aggregate-sha256 adff3aea3317dd3bd7af0886bf6d0d2d1dbf854f96286de7ec642e71248fd762 \
  --reports reports
```

The audit checks capture hashes, the recorded binary identities, trial inventory, stdout hashes
and selected recomputed statistics; it does not reverify binaries or establish measurement
validity, GPU isolation, quality or release qualification. Its source SHA-256 is
`d1e5b1ff869bdd0f2312cd314df57a3efcfec5da60c9a414df7bfc6f4ff9c4aa`; four negative-control tests
and `tools/check.sh` passed. See each report for commands, hashes, measurement scope and limitations.

The [sanitized cold trial series](2026-11-19-phase5-cli/cuda-cold-trials-v1.json), SHA-256
`067d3ed9021045a30d8d87348917fa7e82c28144035841e65a290eba546788d9`, preserves the 90 paired
measured elapsed times and peak RSS values per condition/profile, grouped by original trial order.
It excludes warmups, inputs, generated outputs, paths and raw GPU telemetry. An exporter audited all
seven original capture bundles before extracting these values; its replay was byte-identical, and
privacy/negative controls and `setpriv --inh-caps=-all tools/check.sh` passed. The series allows
independent recomputation of the published statistics without the local bundles:

```sh
setpriv --inh-caps=-all python3 tools/bench/verify_phase5_cold_trials.py \
  --aggregate docs/results/2026-11-19-phase5-cli/cuda-cold-aggregates-v1.json \
  --trials docs/results/2026-11-19-phase5-cli/cuda-cold-trials-v1.json
```

This sanitized series is not a replacement for the raw outputs or telemetry, does not independently
prove their provenance, and does not turn the exploratory shared-GPU screen into a release gate.

## Historical phase evidence

The [Phase 4 final audit](2026-11-19-phase4-audit/phase4-final-audit-v1.md) records the
per-profile text evidence on CUDA and Metal and the accepted exceptions.
The [Phase 3 Sudoku report](2026-11-14-phase3-sudoku/README.md) records the
completed Linux/CUDA and Apple/MLX full-board quality, latency, throughput and
memory comparisons and final publication check. Entries below
retain their historical status at capture time.

| Report | Scope | CUDA | MLX | Model quality |
| --- | --- | --- | --- | --- |
| [2026-11-09: operator capability spike](2026-11-09-cuda-operators/README.md) | 18 synthetic cases; three fresh-process timing runs per runtime | Measured, parity passed; slower composed resampling reported | Pending Linux gate; Mac now available | Not measured |
| [2026-11-10: Sudoku artifacts and oracle](2026-11-10-sudoku-artifacts/README.md) | 238 tensor roundtrips, tokenizer goldens, 56 Python model traces | Byte-exact conversion/readback; load performance/memory pending | Pending Linux gate | Conversion identity only; task quality and Rust model parity pending |
| [2026-11-10: Linux load/memory baseline](2026-11-10-linux-baseline/README.md) | Three-process loader/tokenizer measurements, compile capability | Linux Phase 1 passed; compiled FP16 rounding unsupported | Subsequent report below | Not measured |
| [2026-11-10: Apple MLX phase gate](2026-11-10-mlx-phase1/README.md) | 18 operator cases, 238 tensors, load/memory/tokenizer comparisons | Prior Linux gate passed | Passed; slow/high-RSS Rust loading disclosed | Not measured |
| [2026-11-10: Phase 2 codec oracle](2026-11-10-phase2-oracle/README.md) | 236 tiny / 642 trained codec traces; declared budgets | CUDA reference captured; Rust pending; CPU/CUDA diagnostic failure retained | Phase 2 not started | Reference only |
| [2026-11-10: Phase 2 Apple runtime gate](2026-11-10-phase2-mlx/README.md) | 642-trace qualified adapted baseline; 30 matched fresh-process codec/tokenizer reports | Linux gate already passed | Measured; parity/output checks pass, high native host RSS retained | Not measured |

**Historical Phase 2 optimization sequence:** the earlier remediation was
reopened for the additional five-step plan approved on 2026-11-11. See the
[research and approved plan](../PHASE2-OPTIMIZATION-REVIEW.md), with
[source retrieval metadata](2026-11-11-phase2-optimization-review/sources.json) and
[static estimates](2026-11-11-phase2-optimization-review/derived.json). These are
research/planning artifacts, not new GPU measurements or acceptance. The
[additional optimization baseline checkpoint](2026-11-11-phase2-optimization/README.md)
now publishes refreshed Linux measurements, fresh baseline parity, CPU/CUDA/lifecycle
diagnostics and five unresolved uncertainty cells (73/78 diagnostic audit).
[Lower-risk Linux candidates](2026-11-11-phase2-low-risk/README.md) now show modest
tokenizer allocation reductions and faster reconstruction with unchanged parity;
their 74/78 diagnostic audit retains four uncertainty cells.
[Prepared state and isolated raw upload](2026-11-11-phase2-prepared-state/README.md)
add Linux correctness/cache-drop evidence and lower measured work counts, but
retain an unresolved B1 block timing regression; the public upload API awaits
review and production loading is unchanged.
[Fixed Linux controls and resources](2026-11-11-phase2-linux-controls/README.md)
retain all 360 control processes and six open comparisons (72/78); whole-model
drop/isolation and native retained-output savings are verified. No final new Linux
or Apple gate had yet been accepted at that checkpoint, and Phase 3 had not
started. Historical results below remain valid:
[earlier dual-platform acceptance](2026-11-10-phase2-acceptance/README.md), the
[extension contract](../PHASE2-PERFORMANCE.md) and [initial research/CPU PoC](2026-11-10-phase2-performance-research/README.md).
[Production CUDA remediation](2026-11-10-phase2-cuda-remediation/README.md) now
passes unchanged correctness and removes the codec latency deficit in three-way
measurements. [Extended Linux acceptance](2026-11-10-phase2-linux-acceptance/README.md)
now passes. [Shared loading](2026-11-10-phase2-shared-loading/README.md) and
[compact tokenizer structures](2026-11-10-phase2-compact-tokenizers/README.md)
retain Linux acceptance. [Apple remediation measurements](2026-11-10-phase2-mlx-remediation/README.md)
remove measured loading/memory deficits and pass all trained traces. Fixed
30-triplet controls and lifecycle evidence now close the final Apple gate:
**78/78 comparisons pass on each platform**, with all negative rounds retained.
The following are historical baseline acceptances, not acceptance of the new performance gate. Its reference contract and
[checked shared-runtime construction](2026-11-10-phase2-runtime/README.md) and
[Linux component parity](2026-11-10-phase2-primitives/README.md) exist.
[Complete shared codec parity](2026-11-10-phase2-codec/README.md) now passes tiny
CPU/CUDA and all 642 trained CUDA traces. [Pinned tokenizer assets](2026-11-10-phase2-tokenizers/README.md)
pass exact Linux parity. The [Linux Phase 2 runtime gate](2026-11-10-phase2-linux/README.md)
and [Apple Phase 2 runtime gate](2026-11-10-phase2-mlx/README.md) established the
original matched three-process codec/tokenizer latency, throughput and memory
baseline. Their deficits were remediated before the earlier Phase 2 closure;
the additional approved optimization now requires a separate closure.
The Apple codec/tokenizer [parity report](2026-11-10-phase2-mlx-codec/README.md)
retains the initial long-dot failure and FP32 projection correction; the final
Apple report retains high native host RSS and the adapted-baseline limitation.

**Phase 1 is complete**; see the [acceptance checklist](../PHASE1.md). Earlier rows
retain their historical scope. These are capability/baseline checks, **not** NCM
generation speedups or Rust model parity. The general runtime importer and full
model-quality/performance qualification remain later-phase work.

Follow [REPORTING.md](../REPORTING.md) for immutable bundles, affected-change
reports and release publication. Summaries, compact raw data and source hashes
are public; larger future bundles need durable release-asset links.
