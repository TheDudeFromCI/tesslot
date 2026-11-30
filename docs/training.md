# Training design and milestone boundary

Milestone 1 had no trainer. The current [Qwen/Remix CPU gate](qwen-remix-training.md)
performs actual full-parameter AdamW updates with weighted trajectory loss and
attached projected KV across export chunks. The opt-in echo/corpus experiments
remain separate. The native trainer supports converted Qwen artifacts and is shared
by the foreground CLI and the managed job service.

Full-parameter SFT is mandatory. Every compatible pretrained parameter and all
new window/global parameters must be eligible for optimization. LoRA is not a
replacement. The model owns differentiable execution; the trainer owns schedules,
optimizer updates and normalization; datasets own ordered replay contracts.

## Full trajectory objective

Read a validated complete sample, then execute its tick groups in storage-chunk
order. Compute B targets before insertion and D targets from a shared after-B
snapshot. Accumulate weighted loss numerators and effective weights through the
entire attached graph. Normalize by `max(total_weight,1)` once, backward once,
then update once. Never step or detach at a chunk boundary. If gradient
accumulation spans samples, aggregate numerators/denominators consistently rather
than naively averaging differently weighted sample/chunk means.

Future truncated backpropagation requires a distinct mode and documented objective.
Training/inference equality must hold for equivalent causal context at every
architecture revision, with cache invalidation for closure and replacement.

## Safe job lifecycle (planned)

Jobs are backend-owned and survive browser disconnection. States:
queued → running → pausing → paused → running, or stopping → stopped,
completed, failed. Pause/stop acknowledge only a completed optimizer boundary.
Interrupted mid-update state is not resumable. Before admission, calculate
per-device weights, gradients, optimizer/master states, saved/recomputed
activations, temporary buffers, checkpoint overhead and margin. Explicit offload
configuration is required; PCIe memory is never treated as pooled VRAM.

Milestone 3 starts with seeded SGD/AdamW, learning-rate schedule and warmup,
gradient accumulation/clipping, finite-gradient checks, validation, true metrics
and atomic checkpoints. Mixed precision must verify FP32 accumulation/master
weights as appropriate, finite updates and dtype-specific tolerances.

## Production checkpoint protocol (planned)

Bounded experimental [Qwen/Remix checkpoints](qwen-remix-training.md) already
preserve model/optimizer/tokenizer/data state and exact continuation. The broader
production protocol below still requires scheduler/RNG/device-placement work.

Version checkpoints independently. Write model SafeTensors, optimizer states,
schedule/step, deterministic RNG states, architecture config, tokenizer identity,
dataset fingerprints/export version, training config and placement provenance into
a temporary same-filesystem directory. Flush payloads and a checksum manifest,
atomically publish a completed directory, then atomically update the latest-valid
pointer and fsync the parent. Validate all hashes/shapes/versions on load; ignore
unpublished partial directories. Keep the prior checkpoint until the new manifest
passes validation. Do not deserialize untrusted executable pickle.

Logical tensor names must not encode original device ordinals. Reallocate on a
new supported layer map when resuming; reject impossible capacity/dtype changes
clearly. Backend optimizer/RNG limitations must be recorded, never concealed.

Evaluation will separate exact replay diagnostics from behavioral outcomes:
token accuracy/weighted loss, control/lifecycle, NOOP, slots, tools, visibility,
tick efficiency and task completion. Valid alternative coordination strategies
must not fail simply because their token sequence differs from a reference.
Persist decisions/observations/outcomes in versioned rollout records suitable for
future reward attachment, without selecting or implementing an RL algorithm now.

## Tiny reference trainer

The separate `tesslot-train` crate and `train` CLI implement schedules, weighted
accumulation, SGD/AdamW and checksummed epoch-boundary CPU restart. This is
distinct from the Qwen/Remix workflow; see [Milestone 3](milestone-3.md).

## Managed training jobs

Start the loopback server with an operator-owned catalog:

```sh
cargo run --locked -- serve --training-catalog training-catalog.json
```

The catalog names existing local artifacts. Relative paths resolve from the
catalog directory. The server creates and exclusively locks the state directory.
For example, after converting a local model and exporting compatible trajectories:

```json
{
  "state_dir": "training-state",
  "datasets": {
    "pilot": {
      "export": "datasets/train.jsonl",
      "validation": "datasets/validation.jsonl"
    }
  },
  "models": {
    "kidra": {"directory": "converted-kidra", "max_bytes": 4294967296}
  },
  "runtimes": {"gpu": "runtime-cuda.json"}
}
```

The validation export and runtime map are optional. CPU FP32 is always selectable.
For CUDA, build with `--features cuda` and register an existing runtime plan JSON.
Use a dedicated state directory, and keep dataset, model and runtime files stable
during jobs. HTTP clients select catalog IDs; they cannot supply filesystem paths.
One managed job runs at a time.

Open `/#training` in the dashboard, or use the endpoints under
`/api/window-v1`:

| Method and path | Behavior |
| --- | --- |
| GET `training/datasets` | List dataset, model, and runtime IDs |
| POST `training/jobs` | Start a job with `dataset_id`, `model_id`, and `mode: "full_parameter_sft"` |
| GET `training/jobs`, `training/jobs/{id}` | Read job state, latest update metrics, and last saved step |
| POST `training/jobs/{id}/pause` | Save at a completed optimizer boundary and enter `paused` |
| POST `training/jobs/{id}/resume` | Continue a paused, interrupted, or failed job. Optional JSON `{"runtime_id":"cpu"}` selects a different registered runtime |
| POST `training/jobs/{id}/stop` | Save at a completed optimizer boundary and enter the terminal `stopped` state |

Job creation also accepts `steps` (total updates, default 20),
`checkpoint_every` (default 20), `optimizer` (`sgd` by default or `adamw`),
`learning_rate`, and `runtime_id`. Checkpoint cadence follows total completed
updates across resumes. Pause and stop return immediately. Poll until the
requested state is durable. A subsequent resume can reload the same FP32 weights,
optimizer state, and dataset cursor on a different supported device plan.
Numerical agreement across precision or device changes depends on that plan.

The service keeps the last committed recovery checkpoint per job and may briefly
need disk space for its replacement. A clean server shutdown pauses active
training at a safe boundary. After unexpected process exit, running jobs appear
as `interrupted` and can be resumed explicitly. Live progress ahead of the last
durable checkpoint is replayed. Persisted pause and stop requests survive a
restart at the last durable checkpoint. For export or foreground resume, the
current checkpoint slot is recorded in `training-state/<job-id>/job.json`.
