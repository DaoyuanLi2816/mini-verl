# Release checklist

## v0.18.1 development

- [x] Advance the canonical development version to `0.18.1.dev0`, retaining
  stable documentation and package artifacts on the immutable `v0.18.0` tag.

## v0.18.0 fast single-GPU RL, verl v0.10.0 alignment & scale-out release

- [x] Preserve all 39 frozen scientific result/evidence JSON/JSONL files and immutable v1/v2/v3/v4/v5 compiler identities.
- [x] Unlock managed localhost vLLM rollout for `run.mode=rl` (`logprob_source="hf_recompute"`, `sleep_mode`, explicit `--model` fix, `rollout_logprobs_mismatch` diagnostics) while keeping PG-k1 direct GKD fail-closed, and add chunked `selected_token_log_probs` (`14.24x` peak log-prob VRAM reduction at 1,024 tokens, `max |diff| = 0.0`).
- [x] Add immutable `verl-rl-v0.10-single-gpu-v6` profile (`src/miniverl/bridge/direct_v6.py`) with DAPO (asymmetric clip + soft overlong shaping), chunked-exact GSPO, CISPO, and `forward_kl_topk_tail`.
- [x] Add `miniverl scale-out` cluster launch generator and FP32-verified `miniverl export-merged` standalone HF checkpoint exporter.
- [x] Add zero-core-dependency W&B / TensorBoard trackers, `SimpleInteraction` multi-turn plugin API with automatic observation loss masking, `CountdownEnvironment`, `verl`-compatible GSM8K/Countdown RLVR verifiers, expanded 7-architecture `ArchitectureAdapter`, optional `PairJudgeRewardProvider`, `canifinetune` VRAM advisor, and 3 turnkey Colab notebooks (`notebooks/`).
- [x] Archive reproducible live NVIDIA L4 (22.03 GiB) evidence (`benchmarks/rlvr-v018-v1/l4-gsm8k-rlvr-vllm-v018.json`, `benchmarks/multigpu-single-gpu-v1/l4-multiarch-v018.json`) and responsive desktop/mobile SVGs passing the 60-SVG four-viewport Playwright browser gate.
- [x] Require exact-release-SHA full WSL2 RTX 4080 candidate qualification (attempt 1), green CI, non-publishing release rehearsal, and same-byte OIDC publication before the stable tag ships.

Published on 2026-12-24 from `601c5e36d290fd7e4457813278077083949584c8` via
[full qualification](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51680559120),
[rehearsal](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51689265019), and
[OIDC release](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51691003719).

Public distribution SHA-256:

```text
3eb29c4aadfa75cdbf8d20a9189a6a35bfc884095748751629f7b3d463b069d5  miniverl-0.18.0-py3-none-any.whl
886d5b43c0f87743ef725a6d4314ff019fe23f6c6bcde9868c2fef82da84223e  miniverl-0.18.0.tar.gz
```

[PyPI](https://pypi.org/project/miniverl/0.18.0/) and
[GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.18.0)
serve the same qualified distribution bytes (13 canonical release assets).

## v0.17.1 development

- [x] Advance the canonical development version to `0.17.1.dev0`, retaining
  stable documentation and package artifacts on the immutable `v0.17.0` tag.

## v0.17.0 universal single-GPU release

- [x] Preserve all 39 frozen scientific result/evidence JSON/JSONL files and v1/v2/v3/v4/v5 compiler identities.
- [x] Check native hardware BF16 (`including_emulation=False`) so Turing `sm_75` selects native `float16`.
- [x] Resolve CPU-staged CUDA role dtypes against CUDA (`dtype_device`), halving unquantized 3B/7B PPO peak VRAM.
- [x] Fix `bitsandbytes >= 0.50` nested `_bnb_quant_state` checkpoint resume in `optimizer.safetensors` without pickle.
- [x] Archive reproducible multi-GPU single-GPU systems evidence (`benchmarks/multigpu-single-gpu-v1/`) for Tesla T4 (`4/4`), NVIDIA L4 (`5/5`), and A100-SXM4-80GB (`4/6` plus transparent diagnostics), with responsive desktop/mobile SVG coverage visuals passing the four-viewport Playwright browser gate.
- [x] Require exact-release-SHA full WSL2 RTX 4080 candidate qualification, green CI, non-publishing release rehearsal, and same-byte OIDC publication before the stable tag ships.

Published on 2026-12-23 from `ca8017fac9f5c30cc254f37a45fef65132b9d7f3` via
[full qualification](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51502201040),
[rehearsal](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51512081717), and
[OIDC release](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/51513246583).

Public distribution SHA-256:

```text
2d5aba464492bd1228650973305d69741ee24aa7d478e2e6ee80cc112b27ec15  miniverl-0.17.0-py3-none-any.whl
e6dca294feb0963c9f3d4f68f73893cb3c279825a05c6a1fa2c6e4e1d8668ace  miniverl-0.17.0.tar.gz
```

[PyPI](https://pypi.org/project/miniverl/0.17.0/) and
[GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.17.0)
serve the same qualified distribution bytes (13 canonical release assets).

## v0.16.1 development

- [x] Advance the canonical development version to `0.16.1.dev0`, retaining
  stable documentation and package artifacts on the immutable `v0.16.0` tag.

## v0.16.0 native Hydra release

- [x] Preserve frozen scientific evidence and v1/v2/v3/v4 compiler identities.
- [x] Compose the pinned upstream tree and ordinary overrides without a user-generated intermediate YAML.
- [x] Test actor/critic shuffle, complete-group filtering, failed-group refill,
  physical OOM repartition, cycle interruption and exact tensor replay.
- [x] Regenerate the 16-case native corpus and verify official composition equivalence.
- [x] Exercise installed-wheel PPO/GRPO on RTX 4080 in a development rehearsal,
  including real zero-variance filtering, exact resume and handoff.
- [x] Require exact-release-SHA candidate qualification, green CI, a non-publishing
  release rehearsal and same-byte OIDC publication before the stable tag ships.
- [x] Include native Hydra evidence in the versioned release archive and verify
  current-version archive round trips before candidate qualification.

Published on 2026-09-12 from `7a6ad7d9fa6e05787dca1b950ba6706c36384382` via
[full qualification](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34579023220),
[rehearsal](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34679933372), and
[OIDC release](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34680345232).

- [x] Verify public PyPI files and cryptographic trusted-publisher attestations;
  install core and Hydra from PyPI in a fresh environment without PyTorch.
- [x] Compare all 13 public GitHub assets against the formal workflow artifact;
  check the canonical archive, including `v016/hydra-workflows.json`.
- [x] Verify all 39 historical result/evidence JSON/JSONL files are unchanged.

Native installed-wheel qualification completed PPO 4 actor / 4 critic updates
and GRPO 4 actor updates with 4 filtered groups, exact tensor and semantic-journal
resume, and inspected handoff. Peak reserved memory was 1.502 GiB in both paths.
The reward journal comparison excludes only top-level measured `duration_ms`;
trajectories and advantages remain byte-exact. These are bounded systems checks.

Public distribution SHA-256:

```text
072cb36baf9808869094968c2b09a2aae6d3cc05dd108ca7802f290158182ce8  miniverl-0.16.0-py3-none-any.whl
7b137b66671ef0b1703d0d3fa731a794bf50275eb8858b19cacbd7d060b20278  miniverl-0.16.0.tar.gz
```

[PyPI](https://pypi.org/project/miniverl/0.16.0/) and
[GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.16.0)
serve the same qualified distribution bytes. Local regression passed 2,814 tests
with 82.15% combined coverage; GPU/network suites passed 10/16 tests. Hosted
main CPU CI passed 2,774 tests with 81.96% combined coverage. Full build,
extracted-sdist, clean-install, static, generated-artifact, link/privacy and
four-viewport browser checks passed before publication.

## v0.15.1 development

- [x] Begin from the verified v0.15.0 release and advance the canonical
  development version to `0.15.1.dev0`, keeping stable docs on the release tag.

## v0.15.0 direct-config release

- [x] Preserve all frozen result and task evidence bytes and historical profile identities.
- [x] Check v4 source schema, packaged direct examples and the 12-case compilation audit.
- [x] Run full CPU, pinned upstream conformance, GPU/network, packaging, extracted-sdist,
  privacy/link and four-viewport documentation checks.
- [x] Qualify the exact hosted candidate wheel: direct PPO/GRPO, explicit bindings,
  scheduled validation, exact actor/critic/optimizer resume and inspected handoff.
- [x] Require green PR/main CI before first-attempt full GPU qualification and OIDC release.
- [x] Verify public PyPI hashes/attestation/install and GitHub assets; prepare the
  0.15.1.dev0 state-sync with stable and development documentation.

Published from `659690d92a9ed92a01d1beec0a75873de8b860d5` via
[full qualification](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34442828628),
[rehearsal](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34447536443), and
[OIDC release](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34448233909).
The first rehearsal caught an unregistered evidence role; PR #121 fixed the
archive mapping and the replacement candidate was fully requalified.

This is the release gate and publication record for miniVERL. A checked item
names an invariant exercised on the stated source. Publication begins only
after the exact release commit and its remote checks are green.

## v0.14.1 development

- [x] Begin from verified v0.14.0 and advance the canonical development version
      to `0.14.1.dev0`, retaining stable docs on the immutable release tag.

## v0.14.0 productization

- [x] Package PPO/GRPO workflows and adaptation ledgers; CI-gate six upstream
      sources/seven resolved cases with full field accounting.
- [x] Preserve v1/v2 identities and add v3 prompt-minibatch semantics and
      explicit unsupported objective variants.
- [x] Verify checkpoint-consistent log recovery, behavior/critic identities,
      OOM RNG replay, reward failure handling and strict run inspection.
- [x] Run local non-GPU regression (2,655 passed, 83% branch coverage), 10 GPU
      tests, 16 network tests, pinned conformance and four browser viewports.
- [x] Require an attempt-1 exact-release-SHA full RTX 4080 qualification,
      including both installed product workflows, before publication.
- [x] Require the non-publishing gate to consume the same qualified candidate
      bytes, and require green hosted checks before integration/publication.

## v0.13.1 development

- [x] Begin from the verified v0.13.0 release and advance only the canonical
      development state to `0.13.1.dev0`.

## v0.12.1 development

- [x] Begin from the verified v0.12.0 release and advance only the canonical
      development state to `0.12.1.dev0`.

## v0.13.0 development

- [x] Add the immutable `verl-rl-v0.9-single-gpu-v2` PPO compiler while
      preserving the released v1 bytes and field-rule digest.
- [x] Implement independent critic construction, GAE, clipped value updates,
      actor KL/entropy and transactional actor/critic checkpoints.
- [x] Add the pinned Hugging Face sequence-classifier reward role and phased
      device offload.
- [x] Export actor, critic, Parquet and semantics toward pinned verl v0.9 with
      explicit non-launchable and distributed-not-tested states.
- [x] Require every hosted check to pass before merging, then require a fresh
      attempt-1 full qualification of the exact release SHA on the RTX 4080.
- [x] Require the non-publishing release gate to accept the same wheel,
      qualification and commit before an immutable tag can trigger OIDC.

## v0.12.0 development

- [x] Pin the critic-free RL compiler and conformance fixtures to upstream verl
      v0.9.0 at `483b8a009ba3a97563edee3a19887e4862b8094a`.
- [x] Implement grouped GRPO, Dr.GRPO, RLOO and REINFORCE++ with typed rewards,
      behavior-policy log-probs, optional reference KL and exact resume.
- [x] Add deterministic exact-answer, target-length, environment-verifier,
      weighted-composite and explicit trusted Python API reward paths.
- [x] Add a v0.12 exact-wheel RTX 4080 qualification record to the existing
      full-release promotion and canonical evidence archive.
- [x] Validate implementation commit
      `feed761514c3925dd2290d855baac6d38c417e50`: 2,566 non-GPU/non-network
      tests at 83% branch coverage, 10 local RTX 4080 GPU tests, 16 network
      tests, pinned verl v0.9 conformance, strict docs and four browser widths.
- [x] Require the reviewed release PR and every hosted check to pass before
      qualifying an exact release commit.
- [x] Require an attempt-1, exact-release-SHA WSL2 full qualification; a smoke
      run or evidence from another commit cannot authorize publication.
- [x] Require a non-publishing release dry run to accept the same candidate and
      qualification bytes before the immutable tag triggers OIDC publication.

## v0.11.1 development (superseded by v0.12 scope)

- [x] Begin from the verified v0.11.0 release and advance only the canonical
      development state to `0.11.1.dev0`.

## v0.11.0 development

- [x] Advance the canonical development line to `0.11.0.dev0` while stable
      release and documentation remain at immutable `v0.10.1`.
- [x] Preregister the RTX 4080 Rollout Runtime v2 workload before measuring
      the pre-v0.11 `hf_reference` baseline.
- [x] Freeze the 24-cell `hf_reference` result from exact source commit
      `0d6e0070ae73ef35f718aec3624ee5263ac96e3a` and candidate wheel
      `0256bd9e63ca6ed52999a5073a3577a008581a8d4418062314750d86f21cd5fe`
      before implementing `hf_cached`.
- [x] Add typed policy identity, lifecycle and strict synchronization contracts.
- [x] Qualify `hf_cached` at 64/256/512 response bounds and require at least 2x
      speedup at 256 and 512 without exceeding 14.5 GiB peak total GPU memory.
      The first exact candidate at `690db9b` failed and remains preserved. The
      exact-wheel rerun at `3cfa09b` passed every required cell at 2.375–4.305×
      with a 6,504 MiB peak.
- [x] Add transactional `samples_per_prompt > 1` and exact no-skip/no-duplicate
      resume semantics without changing the published `n=1` profiles.
- [x] Add the new deterministic task-reward plus distillation-advantage profile;
      keep direct GKD and existing PG-k1 identities unchanged.
- [x] Attempt SGLang and measure vLLM on the WSL2 RTX 4080 workload. SGLang
      stopped at CUDA-toolchain compatibility before throughput measurement;
      vLLM 0.28.0 passed the direct-GKD value, sync, memory and teardown gates
      and remains fail-closed for PG log-probabilities.
- [x] Bind v0.11 publication to an attempt-1 exact-candidate WSL2 full
      qualification, non-publishing release dry run and the existing OIDC
      workflow; release smoke alone cannot authorize publication.

## Publication record

### v0.14.0

- [x] [PR #118](https://github.com/DaoyuanLi2816/mini-verl/pull/118) merged after
      all checks passed, at `60afc63da1257e3e22aa6056607a63a90d4d90f1`.
- [x] Attempt-1 full RTX 4080 qualification
      [`34318236880`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34318236880)
      passed, including both installed PPO/GRPO workflows.
- [x] Non-publishing gate
      [`34325442958`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34325442958)
      accepted the same qualified bytes without rebuilding.
- [x] OIDC release
      [`34328973021`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34328973021)
      verified public PyPI hashes, attestations and clean installation, then
      created the [GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.14.0).
- [x] Wheel SHA-256: `f44e607acb2b20608ac217891862374743f7dd443d934664dd8c0349250fbf26`.
      Sdist SHA-256: `fe9584bb9450a183372151dc1dea463d268a01cc3b6181afb4aaf54046825324`.
- [x] This state-sync advances main to `0.14.1.dev0`; merge only with green checks.

### v0.13.0

- [x] Exact-release-SHA WSL2 full qualification run
      [`34224643106`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34224643106)
      passed on attempt 1 for commit
      `8e7bc3b5ff1145ae502cca893b7fffca3e12b6a8`.
- [x] Non-publishing release dry run
      [`34230187298`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34230187298)
      accepted the same candidate and full qualification without rebuilding.
- [x] Tag workflow
      [`34231102925`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34231102925)
      verified PyPI hashes, trusted-publisher attestations and a clean public
      install before creating the
      [v0.13.0 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.13.0).
- [x] PyPI and the GitHub Release expose the identical wheel at SHA-256
      `1284d47c3b981ce1c74bc431254ca49e123ae144b2b49a728d42ff4efdff3a9e`
      and sdist at SHA-256
      `886c2813a31fd58e84370bdf68bab765b8e92f8800cf54cc7f19ad84d9f32c91`.
- [x] This state-sync PR advances main to `0.13.1.dev0`; merge only after its
      required checks pass.

### v0.12.0

- [x] Exact-release-SHA WSL2 full qualification run
      [`34193785555`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34193785555)
      passed on attempt 1 for commit
      `94216828ecab77d5f87a541563f5c2d8951d5a33`.
- [x] Non-publishing release dry run
      [`34197998778`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34197998778)
      accepted the same candidate and full qualification without rebuilding.
- [x] Tag workflow
      [`34198700279`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/34198700279)
      verified PyPI hashes, trusted-publisher attestations and a clean public
      install before creating the
      [v0.12.0 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.12.0).
- [x] PyPI and the GitHub Release expose the identical wheel at SHA-256
      `41a7d59b792b977bc4d81d644fc4429e303493b3c4417a6c213c68ad7b0b345f`
      and sdist at SHA-256
      `38b6f77f27e3986867b5d453c684f7a7b15205809643cfc8470a45e02e3e84ff`.
- [x] This state-sync PR advances main to `0.12.1.dev0`; merge only after its
      required checks pass.

### v0.11.0

- [x] Exact-release-SHA WSL2 full qualification run
      [`33288192471`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/33288192471)
      passed on attempt 1 for commit
      `479695c4980150bc6f7a51bddec2b90c08c8bb98`.
- [x] Non-publishing release dry run
      [`33290350620`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/33290350620)
      accepted the same candidate and full qualification without rebuilding.
- [x] Tag workflow
      [`33290669280`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/33290669280)
      verified PyPI hashes, GitHub trusted-publisher attestations and a clean
      public install before creating the
      [v0.11.0 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.11.0).
- [x] PyPI and the GitHub Release expose the identical wheel at SHA-256
      `d2fb981987b34bc53dfdefa505ded96d019614c69c4d0509360a414e8ab69aca`
      and sdist at SHA-256
      `5ee1de64b2eaf82d7076f11add1f897d99668b245ba3635a8f9bb7260f970b13`.
- [x] This state-sync PR advances main to `0.11.1.dev0`; merge only after its
      required checks pass.

## v0.10.2 development (superseded by v0.11 scope)

- [x] Superseded by the reviewed v0.11 rollout-runtime scope before any v0.10.2
      release was cut.
- [x] Correct v1-readiness prose to record the completed v0.10.1 same-run
      attempt-1 qualification while retaining explicit unsatisfied v1 gates.
- [x] Prepare future GitHub Release evidence with the torch-free canonical
      builder: four principal JSON files, one deterministic subordinate archive,
      one archive manifest and separate distribution/qualification checksums.
- [x] Require the future publisher to enumerate every release asset explicitly;
      no raw qualification directory or wildcard evidence upload is accepted.

## v0.10.1 release

- [x] Begin from the verified v0.10.0 release and advance only the canonical
      development state to `0.10.1.dev0`.
- [x] Build a single hosted-runner candidate and bind the self-hosted RTX 4080
      qualification, release gate and publisher to those exact bytes.
- [x] Add the measured RTX 4080 CUDA manifest, exact constraints and drift
      checker without narrowing ordinary dependency ranges.
- [x] Add v1 readiness, upstream profile lifecycle, runner safety, maintainer
      architecture and repository-settings audit documents.
- [x] Preserve every frozen benchmark and profile identity.
- [x] Require a fresh `[self-hosted, cuda, rtx4080]` first-attempt full
      qualification for the exact release SHA; workflow reruns fail closed and
      a failed attempt requires a new dispatch.
- [x] Require `release_gate.py` to validate the exact candidate manifest,
      candidate bytes and full qualification before any publication job.
- [x] Require the formal dry run to consume same-run
      `candidate-distributions` and `gpu-full-qualification`, preserve the
      complete evidence set and perform no distribution rebuild.
- [x] Require release assets to contain versioned full qualification records
      and the historical `qualification-full-SHA256SUMS`; release smoke alone
      is not accepted. These v0.10.1 names remain immutable, while future
      releases use the canonical layout documented above.

### Maintainer self-review for v0.10.1

- [x] Public API and CLI compatibility reviewed; no published command or option
      silently changed.
- [x] Artifact schemas, transactional boundaries and old-version readers
      reviewed.
- [x] Hostile input, archive, path, secret and privacy regression tests passed.
- [x] Exact-SHA GPU evidence and known-good environment are bound by a
      fail-closed remote gate; release smoke cannot satisfy the full level.
- [x] README, Chinese README, PyPI text, stable/dev docs and limitations agree.
- [x] Owner-only authorship and commit trailers audited.

### After the v0.10.1 tag

- [x] Exact-SHA full qualification run
      [31932226695](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31932226695)
      passed on attempt 1 on one RTX 4080.
- [x] Non-publishing release dry-run
      [31933844796](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31933844796)
      reused the qualified candidate bytes without rebuilding.
- [x] Tag release run
      [31934196365](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31934196365)
      passed OIDC publication, public hashes and attestations, clean install and
      GitHub Release creation.
- [x] Advance subsequent development to `0.10.2.dev0` while stable docs remain
      bound to immutable `v0.10.1`.

## v0.10.0 development

- [x] Begin from the verified v0.9.1 release and `0.10.0.dev0` canonical state.
- [x] Add the versioned internal compatibility-profile registry and profile
      identity binding without an unrestricted plugin loader.
- [x] Add the pinned verl v0.8 policy-gradient k1 profile with scalar, gradient,
      freshness, resume and export conformance.
- [x] Publish bounded RTX 4080 systems evidence for PG k1 and a full SmolLM2
      direct-GKD developer recipe; do not add a task-quality benchmark.
- [x] Add a validation schema and CLI for community hardware records and
      document the measured or explicitly unmeasured Linux/WSL state.
- [x] Pass the local CPU, GPU, network, packaging, docs, generated-artifact,
      privacy, link and owner-only authorship gates on the release candidate.
- [x] Preserve the frozen calculator artifact at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.

## v0.9.1 development

The focused v0.9.1 scope repairs the verl OPD semantic contract: explicit
dtype/quantization/attention settings, pinned trainable student adapters,
logical versus physical batch limits, field-effect evidence and fail-closed
placement legality. Documentation separates the current pure-OPD runtime from
the legacy PPO/reward scaffold. No benchmark result, model revision,
distributed execution or new scientific claim changes.

- [x] Explicit actor/teacher runtime settings and compiler-bound field effects.
- [x] Pinned trainable student-adapter load, validation and lineage.
- [x] Logical/physical batch separation and fail-closed placement capability.
- [x] Current runtime/scale-out documentation separated from the legacy bridge.
- [x] Frozen calculator artifact remains SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.

## v0.8.1 development

- [x] Keep the release to product positioning, migration documentation and an
      explicit vocabulary correction; no algorithm or long GPU workload changed.
- [x] Preserve v0.8.0 tags, public artifacts and frozen benchmark bytes; the
      calculator artifact remains SHA-256 `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.
- [x] Complete the candidate quality, compatibility, package and documentation
      gates; public-distribution checks run after the immutable v0.8.1 tag.

Product head `ec0ffe9d8b75880487dde0d8ee022d82090c685f` passed 2,178 local
non-GPU/non-network tests at 85.06% branch coverage, 8 GPU tests on one RTX
4080, 15 network tests, strict MkDocs and 40 rendered SVG instances across four
Playwright viewports. PR #65 then passed every required Python 3.10-3.13,
training dependency, Transformers boundary, wheel-install, browser and pinned
verl check before squash merge `8d3ebb2`.

## v0.9.0 productization

- [x] Add upstream-shaped override UX with complete source and precedence
      provenance while preserving the repeatable `--set` interface.
- [x] Bind execution to an immutable plan artifact and fail closed when its
      config, data, model, tokenizer or compatibility acceptance has drifted.
- [x] Add a bounded hardware probe with strict cache identity and no updates.
- [x] Add transactional model materialization and a
      realistic one-GPU quickstart without widening the documented algorithm.
- [x] Preserve every frozen scientific artifact and keep distributed verl,
      policy-gradient OPD and unsupported objective semantics fail-closed.

The config-UX candidate accepts ordered override files, repeatable `--set`
values and trailing verl-style assignments while retaining every duplicate in
the machine-readable provenance. The reduced official-field fixture classifies
82 fields (23 exact, 16 semantically conformant, 22 locally reinterpreted,
18 informational-only and 3 unsupported); unsupported objective and FSDP
offload semantics still fail closed. The candidate passed 2,188 local
non-GPU/non-network tests at 85.03% branch coverage, 8 RTX 4080 GPU tests,
13 network tests with 2 environment-dependent skips, strict MkDocs, all 40
rendered SVG instances across four Playwright viewports, package/Twine checks
and the pinned-verl compatibility tests available in the training environment.

The immutable-plan candidate passed 2,196 local non-GPU/non-network tests at
85.01% branch coverage, 8 RTX 4080 GPU tests, and 13 network tests with 2
environment-dependent skips. Determinism and tamper tests cover plan bytes,
source YAML, Parquet files, acceptance, native config, cache identity and
checkpoint identity. Ruff, mypy, actionlint, strict MkDocs, package/Twine,
generated-description, link/text and all four Playwright viewports also pass.

The bounded-probe candidate passed 2,203 local non-GPU/non-network tests at
84.54% branch coverage, 8 RTX 4080 GPU tests and 13 network tests with 2
environment-dependent skips. A real offline RTX 4080 probe of the pinned Qwen3
pair completed in 13.63 seconds with zero parameter updates and no checkpoint;
fresh and exact-cache reuse produced byte-identical plans.

The materialization candidate passed its local path, download/cache, explicit
teacher-merge, rollback, hostile-tree, pinned-verl and launch-state checks; PR
#71 merged as `7e85824`. The final Qwen3 workload consumed 32 distinct prompts
over eight current-policy updates at 3.1914 GiB peak reserved VRAM. An
interruption after update four resumed to byte-identical trajectories, adapter
and optimizer tensors. The pinned SmolLM2-360M/1.7B compatibility smoke also
completed one rollout/scoring/update cycle and PEFT reload; it is not a second
full recipe or quality result.

Final product head `7a36f59d822d9d1393882c19ad4ef56b7364d43e` passed 2,222 local
non-GPU/non-network tests at 83.95% coverage, 8 GPU tests, 15 network tests,
three pinned-verl conformance tests, strict MkDocs and 44 rendered SVG
instances across four Playwright viewports. Clean core and training installs,
extracted-sdist tests/rebuild, package/Twine, text/link/privacy and owner-only
authorship checks passed. PR #72 passed the complete Python 3.10–3.13,
dependency-boundary, wheel, docs and bridge matrix before merge as `fb78f64`.
The historical calculator artifact remains byte-identical at SHA-256
`53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.

## v0.8.0 single-GPU verl OPD pivot

- [x] Implement and validate the documented `verl-opd-v0.8-single-gpu-v1`
      subset against official verl `v0.8.0` commit `7aed6b23`: typed config,
      Parquet prompts, current-policy rollout/teacher/update, token-mean
      `forward_kl_topk`, plan/run, PEFT output and OPD import/export.
- [x] Preserve every frozen benchmark and keep policy-gradient, task-reward,
      multi-teacher, multimodal and distributed semantics fail-closed. The
      calculator benchmark remains SHA-256 `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.
- [x] Complete the v0.8.0 candidate gates; public-distribution verification is
      a post-tag invariant recorded under **After the tag**.

Candidate `4fe229ebd87d2c6ea2e6007033f4fe0cb7877c98` plus validation-record-only
changes passed Ruff, format, mypy, actionlint, strict MkDocs, Markdown/text and
generated-artifact checks; 2,178 CPU tests at 85.30% branch coverage, 8 GPU
tests, 15 network tests and 3 pinned-verl conformance tests. Four Playwright
viewports checked 36 rendered SVG instances and the screenshots were manually
reviewed. The wheel/sdist passed Twine, clean core and `[train]` installs,
pip-only OPD sample/plan/dry-run, and an extracted-sdist test/rebuild whose 142
package-file inventory matched the repository wheel.

## v0.7.1 Product correction

- [x] README, Chinese README, PyPI description and docs landing page lead with
      the installable runtime, hardware boundary, compatibility boundary and
      measured systems evidence; preserved research results follow under
      Research Notes.
- [x] CLI help, doctor wording, project metadata and CFF describe the current
      single-GPU alignment/distillation runtime without promising v0.8
      execution semantics.
- [x] The wheel packages the v0.7 external-study result, schema,
      preregistration and 512 task rows. `evidence show`, `evidence validate`
      and `pilot --builtin-study` work in a clean core-only installation with
      no checkout.
- [x] Ruff, format, mypy, actionlint, CPU/GPU/network tests, strict docs,
      Playwright, package/extracted-sdist, clean installs, bridge and
      frozen-artifact gates pass on the exact release candidate.
- [x] `git shortlog` and commit/body scans show Daoyuan Li as the only source
      author since v0.7.0 and no AI attribution trailers.
- [x] The v0.7.0 tag, published adapter revisions and every frozen benchmark
      remain unchanged.

## v0.7.0 External Alignment Gate evidence release

The preregistered study terminated at checkpoint selection. Later experimental
phases are not unfinished work: they were **not run — scientifically
unauthorized after checkpoint-selection failure**.

- [x] `bridge doctor` validates the bundle tree before opening any file in it.
      Reproduced on Windows with a junction: the hash check walked into a
      directory outside the bundle and the metadata scan reported
      `semantic_secret_key` against a file the bundle did not contain. Symlinks,
      reparse points, non-regular files, escaping entries and oversized trees
      are refused, and a refused bundle reports every check as `not_inspected`.
- [x] The portable metadata privacy scan distinguishes
      `heuristic_passed_full` from `heuristic_incomplete`, records each gap
      with its file and reason, and `--require-complete-metadata-scan` fails on
      an incomplete inspection.
- [x] New extension sidecars are schema version 2 and bind the digest and row
      count of the dataset they are published beside. Sidecars published by
      0.6.0-0.6.3 still read.
- [x] Conversion captures source identity up front and re-checks it before
      publishing, so a report can never describe bytes the conversion did not
      read.
- [x] Output-to-source row provenance is encoded as contiguous runs rather than
      one entry per row, and extension deduplication detail is bounded with an
      exact total.
- [x] The text gate covers Latin-1 range mojibake; two CHANGELOG lines that
      survived v0.6.3 are repaired. The tensor-to-float warnings in
      `test_chunked_equivalence.py` are gone.
- [x] The quality record separates the locally measured commit and platform
      from the exact release commit validated by CI, and states that no GPU
      runner exists.
- [x] External endpoint governance, evaluator adapters, deterministic suite
      reservation, HH-RLHF preparation and two declared candidate lineages are
      present with pinned identities.
- [x] Checkpoint selection completed for two lineages and eight candidates.
      Every candidate measured 0/64 JSONNav retained utility against the
      unchanged `[0.20, 0.90]` gate; no checkpoint was selected.
- [x] Amendment 4 records its post-selection/pre-release timing, the fallback
      lineage-label defect, task-identical selection manifests and unqualified
      judge status. No quantitative value, gate, threshold, endpoint or
      decision changed; final-test access is `not_accessed`.
- [x] Original fallback bytes are preserved at SHA-256
      `53efeb1af196fe8a2fd3733f3f9d6a9ce101fcc76365fc45515adc47cc7d3cd3`;
      the corrected metadata projection is
      `d68ea994672c112b38149c87fed5cb069c26c1be10154187780f98151d19ed65`.
- [x] Primary and fallback source-run selection manifests are both
      `e1e165e3547c7784b17e93b7e665df66ea6cafa70bec093a69377bc6683bc20b`;
      their public LF projections are both
      `2e218db65e39bc7412271e00f7043b287c402c05298bec6618d1a3c3f242a4d5`.
      They were separately generated, task-identical, final-test disjoint and
      are not independent samples.
- [x] The early-stop result is schema validated; 512 privacy-safe JSONNav task
      rows are published with SHA-256
      `694d68cd997bc4b2aa7dd88ebf6572616c9a140fb0df4a672c301095a4f16c7c`.
- [x] Granite Guardian is labelled `unqualified_diagnostic_only`; Granite and
      PairRM qualification, PairRM method preference and teacher qualification
      are `not_run`.
- [x] Teacher qualification: **not run — scientifically unauthorized after
      checkpoint-selection failure**.
- [x] Continuation SFT/DPO/KD/OPD method matrix: **not run — scientifically
      unauthorized after checkpoint-selection failure**.
- [x] Reserved final test: **not accessed — scientifically unauthorized after
      checkpoint-selection failure**; zero tasks scored.
- [x] `miniverl pilot --study-result ...` returns
      `do_not_continue_this_study` / `insufficient_evidence` and preserves the
      existing recipe-evidence path.
- [x] The evidence-release PR's exact final head passes CI, build, docs,
      generated-artifact, visual, package and attribution gates before merge.

## After the tag

- [x] v0.10.0 release run
      [`31785370545`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31785370545)
      completed the full release gate, OIDC Trusted Publishing, per-file
      attestations, exact public install and GitHub Release creation for commit
      `51264f86e8226b1abc6ca1901d379c5e6fabb81e`.
- [x] PyPI and the
      [v0.10.0 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.10.0)
      expose identical files: wheel SHA-256
      `ff6bff4169dc5076fb6f3b10c2e38003dd681fb6513b1a0e3719948af16cc560`,
      sdist SHA-256
      `13eab0de5f339e125a5a9c2cab707efeee28cc32cbe0f35030943ba0eef01ae2`.
- [x] A fresh CPython 3.10 environment installed CUDA PyTorch 2.13.0+cu130 and
      public `miniverl[train,cuda]==0.10.0`; `doctor` reported RTX 4080 CUDA,
      BF16, GPU training and QLoRA capabilities available.
- [x] Advance subsequent development to `0.10.1.dev0`; the main-only docs
      deployment is verified after this state-sync PR merges.

- [x] v0.9.1 release run
      [`31772945981`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31772945981)
      completed the full release gate, OIDC Trusted Publishing, per-file
      attestations, exact public install and GitHub Release creation for commit
      `6c0f3d818c10419e0bfba81f3ad1c5adf24eaf09`.
- [x] PyPI and the
      [v0.9.1 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.9.1)
      expose identical files: wheel SHA-256
      `3cf1bd61b915e8ae57e0cccdc6ca9c017bbe5bcf1b81ac7ed20c7c9ed9808825`,
      sdist SHA-256
      `9fc4e63d6efb70a0b635af4f61c4b01a99d3496634841d7a8e8e6d8d06784e9e`.
- [x] A fresh CPython 3.10 environment installed CUDA PyTorch 2.13.0+cu130,
      public `miniverl[train,cuda]==0.9.1` and bitsandbytes 0.50.1; `doctor`
      reported RTX 4080 CUDA, BF16 and QLoRA capabilities available.
- [x] Advance subsequent development to `0.10.0.dev0`; the main-only docs
      deployment is verified after this state-sync PR merges.

- [x] v0.9.0 release run
      [`31681888075`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31681888075)
      completed the full release gate, OIDC Trusted Publishing, one public
      integrity attestation per file, exact public install and GitHub Release
      creation for commit `bc03d0e6aa5b7646423c460b253ea53070db31de`.
- [x] PyPI and the
      [v0.9.0 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.9.0)
      expose identical files: wheel SHA-256
      `cffc46b433170aecad11539f9f512a37d936827e3dc1e123bb359cbde6557bcc`,
      sdist SHA-256
      `a08b94b63888e0a9038610c60b94493379fdc265034706d56b016572e11a4bed`.
- [x] Advance development to `0.9.1.dev0` in this separate state-sync PR.
- [x] Main dispatch
      [`31682785478`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31682785478)
      published v0.9.0 at the stable documentation root after the Pages
      environment correctly refused direct deployment from the release tag;
      future tag runs build and inspect docs without requesting deployment.

- [x] v0.8.1 OIDC publication run
      [`31666095069`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31666095069)
      uploaded both exact distributions and exposed one PyPI integrity
      attestation per file. Its final verifier correctly checked hashes and
      attestations but then failed on two historical README links that the
      product-surface change had intentionally removed.
- [x] Independently download and byte-compare the workflow artifacts and both
      public PyPI files, verify a clean public core install and attach those
      same files to the
      [v0.8.1 GitHub Release](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.8.1).
      Wheel SHA-256 is
      `7c2a58f900cbab71689f7b229a46b5710b4aa2cbabc42af7526e2da04d9ba93e`;
      sdist SHA-256 is
      `f4bf486b2427d1f37edc7b0afe0c4a4f17ad9da7fbd221b010d4c7d792698789`.
- [x] Advance development to `0.9.0.dev0` in this separate state-sync PR and
      remove the verifier's stale dependency on historical research links.

- [x] Verify the exact v0.8.0 merge-commit release workflow, OIDC publication,
      PyPI attestations, public clean install and GitHub Release.
- [x] PyPI and the GitHub Release expose identical v0.8.0 files: wheel SHA-256
      `1f1e608f894bc79451db752412fd82101b327ab74ffa7726ebcc98aeb66c57b9`,
      sdist SHA-256
      `c2a6576c4583990900baa0f2b36c25fe37959c6bb773d29529cf50606a7dc175`.
- [x] Advance development to `0.8.1.dev0` in this separate state-sync PR.

- [x] v0.7.1 release run
      [`31566663507`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31566663507)
      completed OIDC Trusted Publishing, attestation verification, exact clean
      install and GitHub Release creation for commit
      `830a4ca5d873bce4cdcc7c43a44d827b096e8c0c`.
- [x] PyPI and the GitHub Release expose identical v0.7.1 files: wheel SHA-256
      `7d29669eaf53de0fd9b3056f3d00ad1d61c990fbe4f6cc97ccaf8e628c60e785`,
      sdist SHA-256
      `8131faee22e8b668bb0ff010f92ffafd9224aa046a017ad6f85fe7774301dea1`.
- [x] This separate state-sync PR advances main to `0.8.0.dev0` after v0.7.1.

- [x] Release run
      [`31468663273`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31468663273)
      completed OIDC Trusted Publishing, attestation verification, exact clean
      install and GitHub Release creation for commit
      `148822964dbb73e97ce06ef740f907364166a724`.
- [x] PyPI and the GitHub Release expose identical files: wheel SHA-256
      `469ae44fe414cd5f56af0fe36091cbd8f12ba34072f67132800aebd7e2746420`,
      sdist SHA-256
      `0ec9e43384b749a64e8263c10e314fce1df87769d053939559917400cfecbce4`.
- [x] Issue #39 has an owner-authored public evidence comment and remains open.
- [x] This separate state-sync PR advances main to `0.7.1.dev0` after merge.

## v0.6.4 (superseded by v0.7.0)

- [x] A reward scaffold saved with a UTF-8 byte-order mark parses instead of
      being reported as a syntax error. CPython strips the BOM when it reads a
      source file; the static checker did not, so a scaffold written by a
      Windows editor was refused as unparseable. Found while verifying the
      published v0.6.3 wheel. Two regressions cover it, including one proving a
      BOM cannot hide a top-level call.
- `pinned-profile-smoke` remains excluded from the required-status-check
      list because `verl-bridge.yml` filters on paths and therefore never
      reports on an unrelated pull request. It still runs, and must pass, on any
      pull request that touches bridge code. Revisit if the workflow ever loses
      its path filter.

## v0.6.3 Security, artifact integrity and release-state hardening

- [x] `bridge doctor` executes zero Python from the inspected bundle by
      default: the reward scaffold is parsed with `ast.parse` and verified
      statically, and the marker-file exploit that ran during a v0.6.2
      diagnosis is a regression test.
- [x] A dynamic reward import happens only under
      `--trust-and-import-reward-code`, which warns before running anything and
      reports `untrusted_code_executed: true` rather than claiming isolation.
- [x] Adapter safetensors are validated past the header: dtype and shape byte
      arithmetic, offset ordering, contiguity and full coverage of the data
      segment, then materialization through the official reader. A truncated
      payload is rejected and `--require-adapter-payload` cannot be satisfied
      by a header.
- [x] No input file can be an output file. `import-verl` and `convert-dataset`
      reject exact, relative, symlink, hard-link and case aliases before a
      transaction exists, and `--overwrite` never authorizes destroying a
      source.
- [x] Conflicting miniVERL extension sources fail closed without printing
      extension values; equal duplicates are recorded as deduplication.
- [x] Invalid rows fail conversion unless `--allow-rejected-rows` is given, and
      a partial run reports `complete_dataset_conversion: false`.
- [x] Parquet schema checks read footer metadata only, and the dataset scan
      stops reading row groups once its row or byte bound is reached.
- [x] `python scripts/release_state.py --check` passes: README English and
      Chinese, the docs selector, `PYPI.md`, `CITATION.cff`, the changelog
      comparison link, the quality record and `PROJECT_STATE.md` all agree with
      `release-state.yaml`.
- [x] Every public scientific figure is readable at 390px and the mobile
      readability exemption list is empty.
- [x] Transactional wording is limited to in-process rollback; no multi-file
      crash atomicity is claimed.
- [x] Every frozen scientific artifact remains byte-identical.

### After the v0.6.3 tag

- [x] Annotated tag `v0.6.3` resolves to release commit
      `005a4549da713716e64c3ae80ff55fb131519f79`; release run
      [`31084165317`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/31084165317)
      completed OIDC Trusted Publishing and GitHub Release creation.
- [x] PyPI and the GitHub Release expose identical files. Wheel SHA-256
      `1c620c310e8e4156f515d52128a0f26a037096347a2bc105c63f173e6563f5e0`,
      sdist SHA-256
      `b93d2fad63432ecd680b72fe0bf79f6b0be212af1aab82780ed8e31636edeefe`.
- [x] The PyPI integrity API exposes one Trusted Publisher attestation bundle
      per distribution, bound to `DaoyuanLi2816/mini-verl` and `release.yml`.
- [x] A clean Windows Python 3.12 install from `https://pypi.org/simple`
      reported `miniverl 0.6.3`, kept torch absent, and refused to execute a
      hostile reward scaffold: the top-level marker write never ran and the
      doctor reported `top_level_call` with `code_executed: false`.
- [x] This separate state-sync change advances development to `0.6.4.dev0`.

## v0.6.1 Visual integrity and bridge correctness release

- [x] Alignment Lab publication is generated as one diverging forest chart and
      two row matrices: every arm exposes all three frozen seeds and its mean,
      quantitative marks remain in-domain, and non-teacher query ratios remain
      `— not applicable` rather than being coerced to zero.
- [x] The scoped safety figure states that both sandbox checks tied at zero
      while utility regressed, records the external endpoints as not run, and
      does not imply a broad safety benchmark.
- [x] Desktop and mobile bridge diagrams distinguish the verified local
      runtime, artifact bundle and pinned upstream parse/load smoke from the
      dashed `Distributed execution: NOT TESTED` layer; teacher, reference and
      reward roles are visually separate.
- [x] Material 9.7.7 builds stable and development documentation with search,
      light/dark modes, copy controls and responsive navigation. Playwright
      checks five pages at 1440x900, 1024x768, 820x1000 and 390x844 and uploads
      all 20 screenshots.
- [x] `import-verl` classifies every supported source field as exact, derived,
      informational only, requiring confirmation or unsupported. Incomplete
      profiles publish a non-executable template with `needs_user_input`; no
      calculator data or unspecified same-base teacher is substituted.
- [x] Runnable imports require explicit environment, teacher, loss and schedule
      choices, safely coerce finite scientific notation, reject unresolved or
      non-finite values, and pass `RunConfig` validation before atomic publish.
- [x] Exported bundles report artifact completeness, upstream parse/load,
      model/data smoke, reward completeness, launchability, distributed testing
      and semantic parity separately. The current fail-closed reward scaffold
      remains `launchable: false` and emits `launch.template.sh`.
- [x] Ruff check/format, mypy across 103 source files, actionlint 1.7.12,
      Markdown/link checks, strict MkDocs, generated-artifact byte comparisons,
      SVG semantics, privacy checks and `git diff --check` pass.
- [x] Full non-GPU/non-network suite passes 1563 tests with 6 deselected and
      86% branch coverage; the available GPU suite passes 5 tests and the
      network suite passes 3.
- [x] Wheel/sdist build, Twine, clean core and `[train]` installs, a real toy
      demo, extracted-sdist tests and import/export end-to-end tests pass.
- [x] The calculator result remains byte-identical at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`;
      all RecoveryBench, Consumer Runtime, Alignment Lab and frozen bridge
      result artifacts retain their audited hashes.
- [x] Focused PR [#40](https://github.com/DaoyuanLi2816/mini-verl/pull/40)
      code head `7fed8e7` is green in CI, build, docs and pinned-profile smoke;
      Linux-rendered screenshots were manually inspected at all four widths.
- [x] Release metadata declares exact `0.6.1`; the intended annotated tag is
      exactly `v0.6.1` and will use the existing OIDC-only release workflow.

## After the tag

- [x] Annotated tag `v0.6.1` resolves to release commit
      `48b9e7d9231b5f6cd018f6e927f81df066258f17`; OIDC publication, one
      attestation per file, public hashes, a clean public-wheel install and the
      GitHub Release were verified by tag run
      [`30857762954`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30857762954).
- [x] This separate state-sync change advances subsequent development to
      `0.6.2.dev0`; it merges only after remote checks are green.

Published artifact identity:

- `miniverl-0.6.1-py3-none-any.whl`: SHA-256
  `ef9ce5378e43c0d833b782e431248a0838e3841ace76a8b3a08781dd28007918`
- `miniverl-0.6.1.tar.gz`: SHA-256
  `e5ffd7917035d1f3878b22415dd357cd47fe16b6c77ffdae260e0b85ad7e050f`

## v0.6.0 Verified verl Bridge release

- [x] The documented `single-gpu-online-distillation-v1` profile is pinned to
      official verl `v0.8.0` commit
      `7aed6b230776f963fa09509c10d9c3a767d1102c`; the installed source reports
      `0.8.0.dev0` and no moving branch or mutable revision is accepted.
- [x] The fail-closed importer accepts only 14 named configuration fields; the
      exported bundle supplies the six supported LoRA/reward fields and rejects
      unsupported algorithm, optimizer, distributed-runtime and checkpoint
      semantics instead of claiming PPO/GRPO parity.
- [x] The exact Python 3.12 smoke parses and structurally merges the official
      OmegaConf, loads standard PEFT LoRA and safetensors structure, reads both
      Parquet splits, imports the fail-closed reward scaffold, verifies the
      tokenizer identity, privacy and 14 artifact hashes, and records
      distributed execution as `not tested`.
- [x] Dataset conversion is reversible for the official prompt schema, keeps
      miniVERL extensions in a checksummed sidecar and publishes Parquet through
      a unique temporary file without masking the originating write error.
- [x] Five packaged community records distinguish four existing measured
      artifacts from one explicit `not_measured` preference-teacher template;
      no external adoption, distributed execution or new benchmark result is
      claimed.
- [x] The calculator benchmark JSON remains byte-identical at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`,
      and its generated SVG byte comparison passes; prior tags, negative results
      and public adapter revisions remain unchanged.
- [x] Ruff check/format, mypy across 103 source files, actionlint 1.7.12,
      Markdown/link checks, strict MkDocs, PyPI byte comparison and
      `git diff --check` pass.
- [x] Full non-GPU/non-network suite: **1548 passed**, 6 deselected, **85.53%**
      branch coverage; the available GPU/non-network and network suites each
      pass **3 tests**.
- [x] The focused bridge/packaging suite passes 124 tests; wheel and sdist pass
      Twine, a clean Python 3.10 wheel install passes doctor/community export,
      and the wheel contains all bridge modules and five recipe records.
- [x] The architecture SVG passed native and 820-pixel README inspection; the
      1280 by 640 social preview passed native inspection; GitHub Pages deploy
      run `30794655822` is green and the public site returns HTTP 200.
- [x] Focused PR #36 is green and squash-merged as `0d43310`; synchronized main
      CI and build runs `30794655713` and `30794655722` are green, and exact
      pinned-verl PR smoke run `30794329109` is green.
- [x] Release metadata declares exact `0.6.0`; the intended annotated tag is
      exactly `v0.6.0` and will use the existing OIDC-only release workflow.

## After the tag

- [x] Annotated tag `v0.6.0` resolves to exact release commit
      `6cfbdbb7bbf5c6042def4cf154bfe3c3b6530eea`; OIDC publication, public
      hashes/attestations, clean install and one GitHub Release were verified by
      tag run [`30796058250`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30796058250).
- [x] This post-release state-sync change advances development to
      `0.6.1.dev0`; it merges only after remote checks are green.

Published artifact identity:

- `miniverl-0.6.0-py3-none-any.whl`: SHA-256
  `e5fbb99bf410c27d22d6959f9599dfa4fbac2e940dac63f55c9676f68264abd1`
- `miniverl-0.6.0.tar.gz`: SHA-256
  `2e1d85556875f6d23152220897ba919d8b82bda35c5c78fd48efffa7ec22909d`

## v0.5.0 One-GPU Alignment Lab release

- [x] Public preregistration revision 1.4 freezes three seeds, the common SFT
      checkpoint, four continuation updates, 48 test tasks and the disjoint
      seed-1234 recovery rule at SHA-256
      `71307dbfe9a5bb20c686307cafce8bd254c07af8b69c1bf1c6ec0dbf53a8cde0`.
- [x] All 18 method-by-seed arms completed with 48 ordered paired tasks each;
      864 task rows, strict freshness, verifier decisions and DPO provenance
      pass exact publication checks. No completed final arm was rerun.
- [x] The saturated 100% SFT checkpoint, ties from DPO and offline soft
      distillation, and regressions from continued SFT, standard OPD and
      verifier-gated OPD are all reported without suppressing negative results.
- [x] The frozen result, task rows, state diagnostic and six-page PDF have
      SHA-256 values `584752dccb91654109c357b8ebb12681a12a9c1476a9ba539dd35e4d860a22ef`,
      `8d7fc723436d7377d196fc44046d960e3cb7f0aa81e03d49ef05b627eb84630f`,
      `9e08129ba4cd9e460c189b94b4e421d881ba69e3938f02eac95d251f50c88788`
      and `adbffa967f6b9a25d2cdb0cc4464a93c13db4615a1e91499585fb199285d980b`.
- [x] The legacy calculator JSON remains byte-identical at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`;
      v0.3/v0.4 tags, artifacts and public adapter revisions are unchanged.
- [x] Ruff check/format, mypy, actionlint, Markdown links, generated-artifact
      byte comparison and `git diff --check` pass; four SVGs, banner, social
      preview and every PDF page were visually inspected.
- [x] Full non-GPU/non-network suite: **1508 passed**, 6 deselected, **86.13%**
      branch coverage.
- [x] Available RTX 4080 GPU suite: **5 passed**, 1509 deselected.
- [x] Network suite: **3 passed**, 1511 deselected, including immutable public
      adapters used by the release.
- [x] Wheel and sdist build and pass Twine; clean core and CPU-training wheel
      installs, a real no-network toy demo, and the isolated extracted-sdist
      suite pass at `miniverl 0.5.0.dev0`.
- [x] Focused PR #33 is green and merged as `f9dae54`; synchronized main CI
      and build runs `30788116397` and `30788116373` are green.
- [x] Release metadata declares exact `0.5.0`; the intended annotated tag is
      exactly `v0.5.0` and will use the existing OIDC-only release workflow.

## After the tag

- [x] OIDC publication, public hashes/attestations, clean install and one
      GitHub Release were verified from the same distributions by tag run
      [`30789267409`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30789267409).
- [x] This post-release state-sync change advances development to
      `0.6.0.dev0`; it merges only after remote checks are green.

Published artifact identity:

- `miniverl-0.5.0-py3-none-any.whl`: SHA-256
  `ff60cb747e2ad1fd74575dd8920b11b48c6c16cc97743e94f9583d162d18819c`
- `miniverl-0.5.0.tar.gz`: SHA-256
  `d3340e0526eb4b20bb9ee15960c27c740be0fdacb9a51b029627faa63ca5276d`

## v0.4.0 Consumer Runtime release

- [x] Preregistration revisions 1.1 and 1.2 were public before the sole
      headline run; the eager-attention and FP32-compute amendments retain the
      earlier SDPA and BF16 diagnostics as non-headline negative evidence.
- [x] All eight dual/shared by sequential/2/4/auto cells completed with one
      trajectory digest and one teacher-target digest; all 12 preregistered
      loss, full-gradient and post-update-logit equivalence gates passed.
- [x] The frozen result, profiler and Pareto SVG have SHA-256 values
      `a302da31af99f1d29f1efd4e6b3dbeb6ea4ac956bba102ca8a1bee8dff0319eb`,
      `66111cd7fc876cf1befea3297a1a51bcd99252c0bf8989c029381e1dc155a98b`
      and `98645a668a7832423d28b621262292619615917f037adf7219ff1bf071fb2fea`.
- [x] Typed batching, mask isolation, all three objectives, shared adapter-role
      restoration, optimizer isolation, one-base loading, reference isolation
      and standard student export have focused CPU and tiny-HF coverage.
- [x] The legacy calculator JSON remains byte-identical at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`;
      v0.3 artifacts and negative results are unchanged.
- [x] Ruff check/format, mypy, actionlint, Markdown links, generated SVG byte
      comparison and `git diff --check` pass; native and 820-pixel SVG renders
      were visually inspected.
- [x] Full non-GPU/non-network suite: **1448 passed**, 6 deselected, **86.26%**
      branch coverage.
- [x] Available RTX 4080 GPU suite: **5 passed**, 1449 deselected.
- [x] Network suite: **3 passed**, 1451 deselected, including all immutable
      public adapters used by the current tests.
- [x] Wheel and sdist build and pass Twine; a clean Python 3.10 wheel install
      reports `miniverl 0.4.0.dev0` and passes the core command smoke tests.
- [x] Focused PR #30 is green and merged as `9914c6d`; synchronized main CI
      and build runs `30776659196` and `30776659178` are green.
- [x] Release metadata declares exact `0.4.0`; the intended annotated tag is
      exactly `v0.4.0` and will use the existing OIDC-only release workflow.

## After the tag

- [x] OIDC publication, public hashes/attestations, clean install and one
      GitHub Release were verified from the same distributions by tag run
      [`30777530767`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30777530767).
- [x] This post-release state-sync change advances development to
      `0.5.0.dev0`; it merges only after remote checks are green.

Published artifact identity:

- `miniverl-0.4.0-py3-none-any.whl`: SHA-256
  `8204c2f015e017ff15aadb465d0afa689949979f4aeba3b9b3abcc3f01c2511a`
- `miniverl-0.4.0.tar.gz`: SHA-256
  `b6f87ff3a2a97f926301683b983920082719c893bb22a31759b17b0309b1e053`

## v0.3.0 RecoveryBench release

- [x] Revision-1.3 preregistration predates the valid final run and remains
      byte-frozen at SHA-256
      `9c4c2ec19a56cebb2b2c1c0f3c7e504a9285467c99ae1590488251fbf2ff3934`.
- [x] All three schema-v3 budget results validate; 36 task files, 4,608
      trajectories, 128 task records per arm, task pairing, cold checkpoints,
      frozen datasets and all 75 fresh-policy update versions were audited.
- [x] Negative results, failed teacher candidates, the invalid v1.2 partial
      run and the post-run aborted wall-budget replacement are disclosed and
      excluded from headline analysis.
- [x] Equal-updates, selected-position and cycle-capped wall diagnostics are
      reported without changing the frozen experiment or analysis after seeing
      outcomes.
- [x] The five RecoveryBench publication artifacts and three SVGs have exact
      hash tests; SVG generator output byte-matches the committed figures.
- [x] The six-page technical PDF is data-bound, reproducible byte-for-byte and
      visually inspected on every page; the three SVGs and banner are visually
      clean at their intended sizes.
- [x] The legacy calculator JSON remains byte-identical at SHA-256
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.
- [x] Ruff check/format, mypy, actionlint and `git diff --check` pass.
- [x] Full non-GPU/non-network suite: **1408 passed**, 6 deselected, **86.68%**
      branch coverage.
- [x] Available RTX 4080 GPU suite: **5 passed**, 1409 deselected.
- [x] Network suite: **3 passed**, 1411 deselected, including both immutable
      public teacher adapters.
- [x] Development wheel and sdist build; both pass Twine. Clean Python 3.10
      core and clean Python 3.12 training-extra installs pass their command and
      demo/report/cache smoke tests.
- [x] Extracted sdist passes PyPI-description, Ruff, format, mypy and all 1408
      CPU tests; its rebuilt wheel has the same 81-file package inventory.
- [x] Python 3.10.11 minimum boundary passes with Torch 2.3.1+cpu,
      Transformers 4.51.3, PEFT 0.12.0, Accelerate 0.33.0, NumPy 1.24.4 and
      bitsandbytes 0.43.3. Python 3.13.13 latest boundary passes with Torch
      2.13.0+cpu, Transformers 5.14.1, PEFT 0.20.0, Accelerate 1.14.0, NumPy
      2.5.1 and bitsandbytes 0.50.0.
- [x] Focused PR #27 is green and merged as `bee82d3`; synchronized `main` CI
      and build workflows are green.
- [x] Release metadata declares exact `0.3.0`; the intended annotated tag is
      exactly `v0.3.0` and will use the existing OIDC-only release workflow.

## After the tag

- [x] OIDC publication, public hashes/attestations, clean install and one
      GitHub Release were verified from the same distributions by tag run
      [`30772772078`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30772772078).
- [x] This post-release state-sync change advances development to
      `0.4.0.dev0`; it merges only after remote checks are green.

Published artifact identity:

- `miniverl-0.3.0-py3-none-any.whl`: SHA-256
  `e42404ced88b75ba4ff31541cb3df697da0eee09a68f603e4eadbf69a11d2032`
- `miniverl-0.3.0.tar.gz`: SHA-256
  `006ce418243286dd27e0731090bf9fa1711a1abc962ecfcc4d39807257539cb2`

## Historical v0.2.6 release record

### Version consistency

- [x] Tagged source `v0.2.6` declares package version `0.2.6`.
- [x] `CHANGELOG.md` has a dated `## [0.2.6]` section.
- [x] `CITATION.cff` version and release date match.
- [x] The intended annotated tag is exactly `v0.2.6`.
- [x] The package/project name remains `miniverl`.

### Correctness and lifecycle

- [x] Strict model-output JSON rejects non-finite values, duplicate keys,
      oversized integers, excessive depth/members and invalid surrogates before
      environment execution; protocol-v1 byte fixtures remain unchanged.
- [x] Calculator verifier-v2 requires a complete finite answer and compatible
      units while verifier-v1 remains identifiable for historical artifacts.
- [x] Calculator, JSON-navigation and SQLite direct/rollout/property tests turn
      arbitrary strings into bounded verification results; non-finite SQLite
      answers are malformed rather than process exceptions.
- [x] Deterministic Event-based regressions prove train/evaluate/checkpoint
      save/load/close exclusion, no-mutation losing operations, later and
      repeated close, and READY/terminal/evaluation-only lifecycle behavior.
- [x] Windows multiprocessing regressions prove same-run exclusion before model
      loading, report completion under lock, checkpoint selection under lock,
      bounded timeout, killed-owner recovery and different-run progress.
- [x] Public checkpoint load checks READY before and after exclusive ownership;
      load validation failure preserves model/progress/state and releases the
      guard, while exact resume behavior remains unchanged.
- [x] Evaluation restores the exact prior model mode after success and injected
      failures in rollout, trajectory write, diagnostics, metrics and events.
- [x] Numerical property tests for exact/bucketed objectives, weighted
      reductions, chunking, finite gradients, zero tails and OOM RNG
      equivalence remain green.

### Quality gates

- [x] `git diff --check`.
- [x] `ruff check .`.
- [x] `ruff format --check .`.
- [x] `mypy src/miniverl`.
- [x] Full non-GPU/non-network pytest suite passes with branch coverage above
      the required 80%.
- [x] All GPU tests pass on an NVIDIA GeForce RTX 4080.
- [x] All opt-in network tests pass.
- [x] Transformers 4.51.x and 5.x compatibility checks pass on the PR head.
- [x] The declared minimum Python 3.10 training dependency bundle passes the
      no-network toy/HF contract.
- [x] The current Python 3.13 training dependency bundle passes the same
      contract.
- [x] Core Python 3.10, 3.11, 3.12 and 3.13 checks pass on the PR head.
- [x] `actionlint` passes with the repository's `cuda` self-hosted label
      declared in `.github/actionlint.yaml`.
- [x] No unfinished implementation markers remain under `src`, `tests`,
      `examples` or `scripts`.

### Packaging and clean installs

- [x] A clean `python -m build` produces one `0.2.6` wheel and one sdist.
- [x] `python -m twine check dist/*` passes.
- [x] The wheel contains the report template and no tests.
- [x] The sdist contains the full shipped test surface, including scripts and
      workflow fixtures, and its complete non-GPU/non-network suite passes from
      an extracted directory outside the checkout.
- [x] A wheel rebuilt from the extracted sdist has the same runtime-package
      inventory as the repository wheel.
- [x] A clean core-only wheel install runs `--help`, `--version` and
      `doctor --json` with torch, Transformers, PEFT and bitsandbytes absent
      and unimported.
- [x] A clean install of the same wheel with `[train]` runs demo, inspect,
      report and weights-only standalone eval.
- [x] Reusing the demo output without `--overwrite` fails without changing a
      file; explicit overwrite produces a fresh completed run.

### Artifacts, documentation and hygiene

- [x] Every shipped run recipe validates; every benchmark config resolves.
- [x] The committed benchmark JSON Schema is byte-identical to generated
      output and all published results validate.
- [x] The frozen
      `benchmarks/results/gpu-calc-hard-equal-update-v2.json` SHA-256 remains
      `53fc1d4d5b7adee09618d77ad62d4086ba56b78569832d6fc7c3bcd5c2695bbc`.
- [x] The benchmark SVG remains generated from and bound to that exact JSON.
- [x] All tracked JSON/JSONL parses strictly.
- [x] README and documentation Markdown links pass link checking.
- [x] `PYPI.md` byte-matches its generator, stable repository links use
      `v0.2.6`, and built wheel metadata contains no relative or local links.
- [x] Shareable HTML/Markdown/JSON/YAML and benchmark exports contain no fake
      credential/path sentinel; benign tokenizer/count metadata remains intact.
- [x] No model weights, checkpoints, caches or databases are tracked.
- [x] The banner and benchmark SVG were rendered and visually inspected.
- [x] Benchmark grids begin below their tick labels; the generated dark SVG is
      still bound to the immutable source JSON.
- [x] The supported single-GPU recipe uses automatic bf16/fp16 selection and
      carries no GPU model or VRAM-tier tag.
- [x] The base-vs-`[train]` installation split and v1 scientific confound are
      stated explicitly.
- [x] `PROJECT_STATE.md`, the compatibility policy, support claims and
      dependency boundaries describe the validated implementation.
- [x] No RecoveryBench or unrelated feature expansion was added.

### Trusted publishing readiness

- [x] PyPI reports project `miniverl`; `v0.2.6` is the current public version.
- [x] GitHub environment `pypi` exists and has a deployment branch policy.
- [x] `release.yml` requests `id-token: write`, uses the `pypi` environment and
      publishes only on a tag push.
- [x] The maintainer registered the pending publisher for
      `DaoyuanLi2816/mini-verl`, workflow `release.yml`, environment `pypi`.
- [x] The immutable `v0.2.0` through `v0.2.6` tags, frozen calculator JSON and
      pinned public protocol-teacher adapter are unchanged.

### After the tag

- [x] Annotated tag `v0.2.6` resolves to exact validated merge commit
      `59fe738709526a13f354a744ab763f13530de4d1`.
- [x] Tag workflow
      [`30722451004`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30722451004)
      passed metadata, tests, one-time build, OIDC publication, attestations,
      public verification and GitHub Release creation.
- [x] Public PyPI and GitHub Release wheel/sdist hashes match workflow
      artifacts.
- [x] This green-gated state-sync change advances development to
      `0.2.7.dev0`.

Publication completed on 2026-08-01 UTC:

- [`miniverl 0.2.6`](https://pypi.org/project/miniverl/0.2.6/) exposes Trusted
  Publishing provenance for both distributions.
- [`miniVERL v0.2.6`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.6)
  contains the byte-identical wheel, sdist and `SHA256SUMS`.
- An independent no-cache Windows Python 3.10 install from the public PyPI
  index reported `miniverl 0.2.6`, passed `doctor`, and kept torch,
  Transformers, PEFT and bitsandbytes absent.

Published artifact identity:

- `miniverl-0.2.6-py3-none-any.whl`: SHA-256
  `11d6b001752c41a0100f12c29b125a9dc082703dbeadc6b0317a88ac818d8695`
- `miniverl-0.2.6.tar.gz`: SHA-256
  `91e7b2918286c342cacaf2582dbed57c1e7a1bf4e1064d327e349b1d77c28886`

## Historical v0.2.5 record

- [x] Annotated tag `v0.2.5` resolves to exact validated merge commit
      `a9a84510741b4ade8a405c100affdf1caed55ae6`.
- [x] Tag workflow
      [`30611603505`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30611603505)
      passed metadata, tests, one-time build, OIDC publication, attestations,
      public verification and GitHub Release creation.
- [x] Public PyPI and GitHub Release wheel/sdist hashes match workflow
      artifacts.
- [x] This green-gated state-sync change advances development to
      `0.2.6.dev0`.

Publication completed on 2026-07-31 UTC:

- [`miniverl 0.2.5`](https://pypi.org/project/miniverl/0.2.5/) exposes Trusted
  Publishing provenance for both distributions.
- [`miniVERL v0.2.5`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.5)
  contains the byte-identical wheel, sdist and `SHA256SUMS`.
- An independent no-cache Windows Python 3.10 install from the public PyPI
  index reported `miniverl 0.2.5`, passed `doctor`, and kept torch,
  Transformers, PEFT and bitsandbytes absent.

Published artifact identity:

- `miniverl-0.2.5-py3-none-any.whl`: SHA-256
  `70c98284bce151fc74b508047b354929846efb71c3fe8f451c0d0ba1bec48e9d`
- `miniverl-0.2.5.tar.gz`: SHA-256
  `d30bb07ebca676a3960d4b5c46075a8a2e13e58629b96984e30f8f7bab67dce0`

## Historical v0.2.4 record

- [x] Annotated tag `v0.2.4` resolves to exact validated commit
      `57dec193af88b462dcc41d82fc6fecb813e161fd`.
- [x] Tag run
      [`30522484949`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30522484949)
      passed metadata, tests, one-time build, OIDC publication and attestation
      generation. Recovery run
      [`30524088015`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30524088015)
      verified the original artifacts, public hashes/attestations and clean
      install, then created the GitHub Release without rebuilding or uploading.
- [x] Public PyPI and GitHub Release wheel/sdist hashes match the original
      workflow artifacts.
- [x] Development advances to `0.2.5.dev0` through a green state-sync PR.

Publication completed on 2026-07-30:

- [`miniVERL v0.2.4`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.4)
  contains the byte-identical wheel, sdist and `SHA256SUMS`.
- An independent no-cache Windows Python 3.10 install from the public PyPI
  index reported `miniverl 0.2.4`, passed `doctor`, and kept torch,
  Transformers, PEFT and bitsandbytes absent.

Published artifact identity:

- `miniverl-0.2.4-py3-none-any.whl`: SHA-256
  `3f5a239bbbd2f85217cf11f691fbb63f647092f67b82da4de38bd6907c5ab0f1`
- `miniverl-0.2.4.tar.gz`: SHA-256
  `03f0e844df2c91deed5c211cdd2dd598d22f03d59d99cd8e792a58211c0b2296`

## Historical v0.2.3 record

Publication completed on 2026-07-29:

- [x] Annotated tag `v0.2.3` resolves to exact validated commit
      `38924da743180e6767f1e3b252feafdccd70759b`.
- [x] Release run
      [`30513947051`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30513947051)
      passed metadata, tests, build, OIDC publication, public verification and
      GitHub Release creation.
- [x] Public PyPI hashes and Trusted Publishing attestations match the workflow
      artifacts; clean workflow Python 3.12 and independent Windows Python 3.10
      core installs reported `miniverl 0.2.3`.
- [x] The
      [`miniVERL v0.2.3`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.3)
      GitHub Release contains the byte-identical wheel, sdist and `SHA256SUMS`.
- [x] Development advanced to `0.2.4.dev0`.

Published artifact identity:

- `miniverl-0.2.3-py3-none-any.whl`: SHA-256
  `033e51bfbdae20a91d942ef7a5c22ef6c8a00317cc9b775b102d303f2e1a6619`
- `miniverl-0.2.3.tar.gz`: SHA-256
  `6f7d20fd4b4a90e6a3fe1e97c9ced26268e013bb87462ba75a7d09510bd2f011`

## Historical v0.2.2 record

Publication completed on 2026-07-29:

- [x] Annotated tag `v0.2.2` resolves to exact validated commit
      `518590cb43ff788fa65f73ee9cf3a7afb6dfba5a`.
- [x] Release run
      [`30494182647`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30494182647)
      passed metadata, tests, build, OIDC publication, public verification and
      GitHub Release creation.
- [x] Public PyPI hashes and Trusted Publishing attestations passed; clean
      Python 3.10 and workflow Python 3.12 core installs reported
      `miniverl 0.2.2`.
- [x] The
      [`miniVERL v0.2.2`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.2)
      GitHub Release contains the byte-identical wheel, sdist and `SHA256SUMS`.
- [x] Development advanced to `0.2.3.dev0`.

Published artifact identity:

- `miniverl-0.2.2-py3-none-any.whl`: SHA-256
  `1ead97173bb11ce3da963b94f628df825a5b14648fed488cf4d88c47cba9dd59`
- `miniverl-0.2.2.tar.gz`: SHA-256
  `3951dd4addc5d85b3e58ce72ecffac65c38bf2eab951d2c08cce8f20c886185c`

The first two install-verification attempts saw PyPI's JSON/file APIs before
the public simple index had propagated. Attempt 3 passed unchanged. The
post-release workflow now retries that final public-index install so future
releases do not report this expected propagation window as a package defect.

## Historical v0.2.1 record

Publication completed on 2026-07-29:

- [x] Create annotated tag `v0.2.1` on exact validated commit
      `591881b0d094f5c53ff47a9419e679b762fb44b0`.
- [x] Verify release run
      [`30474597179`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30474597179)
      tests and builds the distributions once.
- [x] Verify OIDC publication, public PyPI hashes and Trusted Publishing
      attestations for
      [`miniverl 0.2.1`](https://pypi.org/project/miniverl/0.2.1/).
- [x] Verify the
      [`miniVERL v0.2.1`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.1)
      GitHub Release contains the same wheel, sdist and
      `SHA256SUMS`.
- [x] Install public `miniverl==0.2.1` in a clean Windows environment and run
      `miniverl --version` plus `miniverl doctor --json`; the core verdict
      passed and Torch remained absent.
- [x] Open the post-release state-sync change and advance development to
      `0.2.2.dev0`.

Published artifact identity:

- `miniverl-0.2.1-py3-none-any.whl`: SHA-256
  `0177d50026da86047c2a03f90e7786c794b26c5b0d6fef193c58ed35c08d8cda`
- `miniverl-0.2.1.tar.gz`: SHA-256
  `80f890c1ab8be0ccdf6c5ce293a5c4d7bb6a6f7ab7a57db34090384fcaa7e16c`

Independent downloads from PyPI and the GitHub Release reproduced both
digests.

## Historical v0.2.0 record

Tag workflow
[`30421231859`](https://github.com/DaoyuanLi2816/mini-verl/actions/runs/30421231859)
published `v0.2.0` from commit
`6092706b4a4e750c4571d7d6a7decbc26af851b2` on 2026-07-28
(2026-07-29 UTC).

- Wheel SHA-256:
  `cf850a6333483a3ee22c0c0e98df1e1b2e6faa184480573e0666658b53a29262`
- Sdist SHA-256:
  `3d5107b4f6351204335f800ce924208843f08f54441378bd9f25c3c6fa17456b`
- PyPI:
  [`miniverl 0.2.0`](https://pypi.org/project/miniverl/0.2.0/)
- GitHub:
  [`miniVERL v0.2.0`](https://github.com/DaoyuanLi2816/mini-verl/releases/tag/v0.2.0)
