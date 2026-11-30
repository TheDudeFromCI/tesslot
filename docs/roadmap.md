# Implementation roadmap

Milestone 1 delivers a runnable reference baseline. It does not make production
training or GPU claims. [Testing](testing.md) and the completion report record
executed checks and unsupported areas.

| Milestone | Dependencies | Executable completion criteria |
|---|---|---|
| 1: foundation | Pinned Remix contract | Workspace/CLI/config, multi-window CPU oracle, strict native validator, canonical fixtures, causality/equivalence/loss tests, operational status API, live dashboard, versioned schemas/ADRs |
| 2a: numerical gates | 1 | Port tiny oracle to an autograd backend; all trainable parameters have finite gradients; finite differences and CPU equivalence; explicit mask and attached-chunk gradient tests; checkpoint/recompute parity |
| 2b: Qwen3 metadata/import | 2a for execution; metadata work can start from 1 | Actual HF config/tokenizer/SafeTensors metadata parsing; tiny shape fixtures; explicit conversion report, tied weights, native controls and seeded new components; no silent discarded tensors |
| 2c: initial CUDA | 2a/2b | Single-device forward and backward, FP32/BF16/FP16 comparisons with declared tolerances, training/incremental/cache equality; hardware tests opt in; real dual-device capability gate before production backend commitment |
| 3a: full-parameter SFT | 2 | Whole-trajectory weighted objective and attached graph; SGD/AdamW, schedules, accumulation/clipping, finite-gradient checks, deterministic split/shuffle and evaluation on tiny exports |
| 3b: checkpoint/job lifecycle | 3a | Atomic checksummed checkpoint + optimizer/RNG/schedule state; interruption/restart and changed-device resume; persistent jobs, measured metrics, safe stop/pause |
| 3c: 0.6B feasibility | 3a/3b; often 4 memory mechanisms | Authorized optional weights; preflight measured/estimated memory report; real full-parameter experiment with validation, documented OOM/precision limitations |
| 4: asymmetric multi-GPU | 2 gates, 3 tiny trainer | Explicit layer map, optional per-device budgets, forward/backward/optimizer parity, activation recomputation, and probes for transfers, memory and 1.7B feasibility |
| 5: production inference | 2, resource interface; 4 for multi-GPU | Native sampling, incremental projected KV, replacement invalidation, persistent sessions, cancellation/model management, SSE/WS reconnect and backpressure tests, inference workspace |
| 6: agent runtime | 5, SQLite/events/auth | Real scoped tools/registry, async scheduling/deadlines/cancellation, persistent projects/tasks/artifacts, external specialist adapters, audit/authorization tests and agent workspace |
| 7: evaluation/optimization | 3/5/6 | Exact and behavioral metrics, regression reports, benchmark reproducibility, measured GPU bottlenecks, optimized attention parity and evaluation workspace |

## Original milestone-2 plan (historical)

1. Port the tiny model to Burn/Flex without changing the versioned query/memory
   semantics. Compare every row's logits, all parameter gradients and one update
   with finite differences. Keep the f64 oracle as a separate implementation.
2. Run two real NVIDIA GPUs through `to_device` forward/backward and optimizer
   parity, including heterogeneous generations and constrained asymmetric budgets.
   Profile actual transfer/staging. This gate may precede full GPU scheduling.
3. Prove graph-preserving recomputation and attached storage-chunk gradients on
   the real model. Escalate a framework limitation before committing the architecture.
4. Implement config/tokenizer/SafeTensors metadata validation and tiny conversion
   fixtures before any optional pretrained download. Inspect actual names/shapes.
5. Implement single-device Qwen-derived local blocks, global attention and
   conversion initialization, then CUDA numerical tolerance/equivalence tests.

Maintain a backend decision log with results, versions, devices and limitations.
Do not declare production selection based solely on the CPU probes. Full SFT at
0.6B with Adam-family state may require milestone-4 memory techniques; the schedule
does not promise it fits one workstation GPU before measuring.

Future work: approximately 4B feasibility, RL rollout/reward storage and policy
updates, client libraries (Python deferred), alternative backends/platforms and
distributed cluster execution. Keep decision/observation/outcome records versioned
so future RL does not require redesigning the agent protocol.

## Current milestone-2 increment

The [completion increment](milestone-2-completion.md) implements complete append-only
pretrained conversion, strict sharded loading, explicit runtime ownership/precision,
model-level NVIDIA gates and exact target-prefix recomputation. CPU gates and the
[nine workstation CUDA gates](validation/milestone-2-cuda.md) pass; Milestone 2
is complete at the tiny reference-model scope.

CPU evidence also includes the [tiny base model](tiny-qwen-experiment.md),
[two-window echo](two-window-echo.md), [held-out copying](echo-generalization.md)
and [whole-trajectory Qwen/Remix execution](qwen-remix-training.md).
Next, implement trajectory-level evaluation, correct accumulation and backend jobs.
Large pretrained SFT uses explicit device plans and per-device budgets. The asymmetric
two-device FP32 numerical gate has passed; multi-device mixed precision and
production memory/performance qualification remain Milestone 4 work.

## Current milestone-3 increment

Milestone 3a delivers tiny CPU full-parameter SFT, including attached trajectory
objectives, SGD and AdamW, schedules, accumulation, clipping and evaluation.

Milestone 3b adds epoch checkpoints for the CPU reference, periodic Qwen/Remix
checkpoints, and [persistent local jobs](training.md#managed-training-jobs).
The training API and dashboard support update-boundary pause/stop, restart
recovery, and resuming on a selected runtime plan. The tiny-Qwen CPU fixture
verifies persistent controls and a runtime-plan change across resume.

Milestone 3c uses the working single-device 0.6B CUDA training baseline reported
by the operator. The opt-in [capacity suite](local-regression-tests.md) records
hardware-specific limits without making them an implementation prerequisite.
A post-milestone CUDA regression run is reserved for the operator before
Milestone 4. Memory optimization, 1.7B feasibility and broader multi-device
qualification remain subsequent work.

## Milestone 4 completion

Native runtime plans can specify independent [per-device memory budgets](local-regression-tests.md#hardware-and-placement-profiles).
Admission accounts for FP32 model and transactional optimizer state on the root
and layer owners. Foreground and managed training use the same checks, including
when resuming with a different runtime plan. Transactional SGD releases each
gradient as its candidate weight is built. Window exchange reuses differentiable
copies of shared tensors on each owner within a frame.

The maintainer reported CUDA verification on November 30, 2026 and confirmed
that acceptance is independent of workstation VRAM capacity. Milestone 4 is
complete at the CUDA implementation and qualification scope. The [profiling
procedure](milestone-4.md) documents opt-in memory and transfer measurements
and a bounded 1.7B probe for operators evaluating a specific setup.
