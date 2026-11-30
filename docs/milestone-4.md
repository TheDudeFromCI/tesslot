# Milestone 4 hardware qualification

On November 30, 2026, the maintainer reported that CUDA verification passed.
The workload details and per-run measurements remain unrecorded. CPU CI
passed on the implementation commit. [CI run](https://github.com/TheDudeFromCI/tesslot/actions/runs/46380484184)

The runtime assigns embeddings, the output head and shared window exchange to
the root and assigns every local layer to its declared owner. A training plan
can specify an independent memory budget and reserve per owner. Copying shared
weights and masks once per owner per frame keeps the shared weights in the same
autograd graph as all the consuming layers.

Transactional SGD holds original weights until every candidate passes its
finite check. Each validated candidate takes the place of its consumed
gradient. For an owner with `W` FP32 parameter bytes and a largest weight tensor
of `L` bytes, the known update estimate is `2W + L`. Multi-target replay can
have a second gradient set, so its SGD admission uses `3W + L`. AdamW keeps its
conservative `7W` transactional admission. These figures exclude workload and
allocator costs beyond an allowance supplied in the runtime plan.

## Dual-device qualification

Use two NVIDIA GPU UUIDs in visible-ordinal order. With a converted 0.6B model
and the matching native fixtures, run a profile that places layers on both
devices. Supply the current free memory for each plan entry before subtracting
the reserve. The example 28-layer plan assigns the root and first 15 layers to
ordinal zero. Edit it for the hardware and precision under test.

```sh
cargo build --release --locked -p tesslot-cli --features cuda
set -o pipefail
python3 scripts/test-pretrained.py \
  --model-dir /path/to/converted-0.6b \
  --gpu-uuid GPU-LARGER --gpu-uuid GPU-SMALLER \
  --runtime-plan /path/to/two-gpu-plan.json \
  --tesslot-bin target/release/tesslot \
  --capacity-case capacity-w02-t016 --pilot-steps 4 --compare-recompute --json \
  | tee milestone-4-dual.jsonl
```

The selected precision runs through the three-layer Qwen gates. The dual
case compares forward and all named gradients with CPU, verifies that AdamW
weights and moments survive moving the root and changing the layer split, and
compares continued updates with the uninterrupted and recomputed runs.

`--compare-recompute` runs the same no-checkpoint SGD update in fresh processes,
first with the attached trajectory graph and then with exact target-prefix
replay. It checks matching losses and gradient norms and reports wall time,
per-GPU baseline and sampled peak, and their difference across modes.
The readings are whole-device GPU usage at sample times. Sampling can miss
short peaks, and the reported difference can be zero or negative for a workload.

The same report contains synchronized Burn `to_device` copy timings for
16 KiB and 16 MiB in both directions. These are effective application copy
rates, including synchronization. The probe does not identify peer-to-peer
versus host-staged routing or measure model traffic as PCIe counters.

## Bounded 1.7B feasibility

The [example runtime](../examples/runtime-1.7b-3060-5060.json) assumes an RTX 3060
12 GiB at ordinal zero, an RTX 5060 8 GiB at ordinal one and 1 GiB of reserve
per GPU. Verify free memory before setting the plan values. For Qwen3-1.7B with
24 windows and a 151,947-row converted vocabulary, the tensor manifest implies
1,729,065,984 trainable parameters, with tied embeddings counted once.

| Device | FP32 weights | Known single-target SGD | Nominal headroom after reserve |
| --- | ---: | ---: | ---: |
| RTX 3060, root and layers 0–14 | 4.00 GiB | 9.17 GiB | 1.83 GiB |
| RTX 5060, layers 15–27 | 2.44 GiB | 4.92 GiB | 2.08 GiB |

The same split exceeds the nominal per-device budgets for multi-target SGD
replay and FP32 AdamW. The single-target estimate leaves activation and
allocator costs to the hardware run.

Use an existing local HF model directory and convert it with `--windows 24
--max-bytes 8589934592`. If the converted tokenizer differs from the checked-in
fixture manifest, generate matching native fixtures as described in the
[local regression procedure](local-regression-tests.md#tokenizer-layout-and-restoration).

```sh
set -o pipefail
python3 scripts/test-pretrained.py \
  --model-dir /path/to/converted-1.7b \
  --gpu-uuid GPU-3060 --gpu-uuid GPU-5060 \
  --runtime-plan /path/to/1.7b-runtime.json \
  --tesslot-bin target/release/tesslot --max-bytes 8589934592 \
  --feasibility-only --json | tee milestone-4-1.7b.jsonl
```

Feasibility requires one finite full-parameter SGD update on the compiled
single-target trajectory, with before/after loss and per-device memory samples.
A passed probe qualifies that workload and layout. Capacity limits, timeouts and
allocator failures are recorded separately. The probe publishes no checkpoint.
