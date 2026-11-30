//! Opt-in model-level hardware qualification. No NVIDIA hardware is required by ordinary CI.
#![cfg(feature = "cuda")]
use burn_tensor::{DType, Device, Tensor};
use std::{fs::File, io::Cursor, path::Path, time::Instant};
use tesslot_dataset::{Limits, Reader, Sample, TokenizerIdentity};
use tesslot_tensor::qwen::{
    Model,
    optimizer::AdamWConfig,
    remix::Execution,
    runtime::{Plan, Precision, Target},
};
fn devices() -> usize {
    let Ok(output) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=index", "--format=csv,noheader"])
        .output()
    else {
        return 0;
    };
    if !output.status.success() {
        return 0;
    }
    let count = String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|s| !s.trim().is_empty())
        .count();
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(v) if v.trim().is_empty() || v.trim() == "-1" => 0,
        Ok(v) => count.min(v.split(',').count()),
        Err(_) => count,
    }
}
fn identity() -> TokenizerIdentity {
    serde_json::from_slice(include_bytes!("../../../fixtures/tokenizer-identity.json")).unwrap()
}
fn sample() -> Sample {
    Reader::new(
        Cursor::new(include_bytes!("../../../fixtures/autograd.jsonl")),
        identity(),
        Limits::default(),
    )
    .unwrap()
    .next()
    .unwrap()
    .unwrap()
}
fn model() -> Model {
    let mut c = tesslot_model::qwen::Config::from_json(include_bytes!(
        "../../../fixtures/tiny-qwen/config.json"
    ))
    .unwrap();
    c.num_hidden_layers = 3;
    c.vocab_size = 101;
    c.bos_token_id = 1;
    c.eos_token_id = 2;
    c.max_position_embeddings = 256;
    let w = tesslot_artifacts::qwen::random_source(&c, 42, 256 * 1024).unwrap();
    let b = tesslot_artifacts::encode_f32(&w).unwrap();
    Model::remix_from_aligned(c, &b, identity(), 7, 42, true).unwrap()
}
fn flat(t: burn_tensor::Tensor<2>) -> Vec<f32> {
    t.into_data().try_to_vec().unwrap()
}
fn compare(a: &[f32], b: &[f32], tolerance: f32) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance * (1.0 + b.abs()),
            "{a} vs {b}, tolerance {tolerance}"
        );
    }
}
fn checkpoint_tensors(path: &Path) -> tesslot_artifacts::Tensors {
    let mut file = File::open(path).unwrap();
    let expected: std::collections::BTreeMap<_, _> = tesslot_artifacts::inspect(&mut file)
        .unwrap()
        .tensors
        .into_iter()
        .map(|(name, tensor)| (name, tensor.shape))
        .collect();
    tesslot_artifacts::import(
        &mut file,
        &tesslot_artifacts::Mapping {
            sources: expected
                .keys()
                .map(|name| (name.clone(), name.clone()))
                .collect(),
            expected,
            initialize: Default::default(),
        },
        &Default::default(),
        2 * 1024 * 1024,
    )
    .unwrap()
}

fn compare_checkpoint_tensors(a: &Path, b: &Path, tolerance: f32) {
    for file in ["model.safetensors", "optimizer.safetensors"] {
        let a = checkpoint_tensors(&a.join(file));
        let b = checkpoint_tensors(&b.join(file));
        assert!(a.keys().eq(b.keys()));
        for (name, (shape, values)) in a {
            assert_eq!(shape, b[&name].0, "{name}");
            compare(&b[&name].1, &values, tolerance);
        }
    }
}
fn run(precision: Precision, dual: bool) {
    let required = if dual { 2 } else { 1 };
    if devices() < required {
        eprintln!("SKIP model CUDA gate: requires {required} visible GPU(s)");
        return;
    }
    let s = sample();
    let mut cpu = model();
    let mut gpu = model();
    let plan = Plan {
        root: Target::Cuda { index: 0 },
        layers: vec![
            Target::Cuda { index: 0 },
            Target::Cuda {
                index: usize::from(dual),
            },
            Target::Cuda {
                index: usize::from(dual),
            },
        ],
        precision,
        parameter_budget_bytes: 256 * 1024,
        device_budgets: None,
    };
    gpu.configure_runtime(plan.clone()).unwrap();
    let tol = match precision {
        Precision::F32 => 4e-4,
        Precision::Tf32 => 0.01,
        Precision::Bf16 => 0.04,
        Precision::F16 => 0.01,
    };
    let full = cpu.remix_forward(&s, Execution::Dense).unwrap();
    let cached = gpu.remix_forward(&s, Execution::Chunked).unwrap();
    let dense = gpu.remix_forward(&s, Execution::Dense).unwrap();
    for ((cpu, gpu), dense) in full.iter().zip(&cached).zip(&dense) {
        assert_eq!(cpu.row_index, gpu.row_index);
        compare(&flat(gpu.logits.clone()), &flat(cpu.logits.clone()), tol);
        compare(&flat(dense.logits.clone()), &flat(gpu.logits.clone()), tol);
    }
    let a = cpu
        .remix_gradients(&cpu.remix_loss(&full, &s).unwrap())
        .unwrap();
    let b = gpu
        .remix_gradients(&gpu.remix_loss(&cached, &s).unwrap())
        .unwrap();
    for (name, gradient) in &a {
        compare(&b[name], gradient, tol);
    }
    if dual {
        let (_, replayed) = gpu.recomputed_remix_gradients(&s).unwrap();
        assert!(replayed.keys().eq(b.keys()));
        for (name, gradient) in &b {
            compare(&replayed[name], gradient, tol);
        }
    }
    assert!(
        b["model.layers.0.self_attn.v_proj.weight"]
            .iter()
            .any(|x| x.abs() > 1e-8),
        "first partition must receive later-loss gradients"
    );
    assert!(
        b["kidra.exchange.out.weight"]
            .iter()
            .any(|x| x.abs() > 1e-8),
        "shared exchange must receive gradients across layers"
    );
    cpu.enable_adamw(AdamWConfig::default(), 0.001).unwrap();
    gpu.enable_adamw(AdamWConfig::default(), 0.001).unwrap();
    cpu.train_remix_step(&s).unwrap();
    gpu.train_remix_step(&s).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("gpu");
    gpu.save(&path).unwrap();
    let mut resume = Model::restore(&path, true).unwrap();
    resume.configure_runtime(plan.clone()).unwrap();
    cpu.train_remix_step(&s).unwrap();
    gpu.train_remix_step(&s).unwrap();
    resume.train_remix_step(&s).unwrap();
    let logits = |m: &Model| {
        flat(
            m.remix_forward(&s, Execution::Dense)
                .unwrap()
                .last()
                .unwrap()
                .logits
                .clone(),
        )
    };
    compare(&logits(&gpu), &logits(&cpu), tol);
    compare(&logits(&resume), &logits(&gpu), 1e-5);
    if dual {
        let other = Target::Cuda { index: 1 };
        let mut changed = Model::restore(&path, true).unwrap();
        changed
            .configure_runtime(Plan {
                root: other.clone(),
                layers: vec![other.clone(), other, Target::Cuda { index: 0 }],
                ..plan.clone()
            })
            .unwrap();
        let moved = temp.path().join("moved");
        changed.save(&moved).unwrap();
        compare_checkpoint_tensors(&path, &moved, 0.0);
        changed.train_remix_step(&s).unwrap();
        let mut replay = Model::restore(&path, true).unwrap();
        replay.configure_runtime(plan).unwrap();
        replay.train_remix_recomputed(&s).unwrap();
        let uninterrupted = temp.path().join("uninterrupted");
        gpu.save(&uninterrupted).unwrap();
        for (name, model) in [("changed", &changed), ("replayed", &replay)] {
            compare(&logits(model), &logits(&gpu), tol);
            assert_eq!(gpu.step, model.step);
            assert_eq!(
                gpu.remix_state().unwrap().completed_samples,
                model.remix_state().unwrap().completed_samples
            );
            let saved = temp.path().join(name);
            model.save(&saved).unwrap();
            compare_checkpoint_tensors(&uninterrupted, &saved, tol);
        }
        eprintln!("PASS dual CUDA changed placement and recomputed AdamW weights/moments/cursor");
    }
    eprintln!(
        "PASS model CUDA: precision={precision:?}, dual={dual}, full/cached/all-gradients/AdamW/checkpoint"
    );
}
#[test]
#[ignore = "NVIDIA model-level FP32 full-parameter gate"]
fn qwen_cuda_f32() {
    run(Precision::F32, false)
}
#[test]
#[ignore = "NVIDIA model-level BF16 gate"]
fn qwen_cuda_bf16() {
    run(Precision::Bf16, false)
}
#[test]
#[ignore = "NVIDIA model-level FP16 gate"]
fn qwen_cuda_f16() {
    run(Precision::F16, false)
}
#[test]
#[ignore = "requires two NVIDIA GPUs; asymmetric layer and shared-parameter gradients"]
fn qwen_dual_cuda() {
    run(Precision::F32, true)
}

#[test]
#[ignore = "NVIDIA backend-native TF32-permitted GEMMs with FP32 master parameters"]
fn qwen_cuda_tf32() {
    run(Precision::Tf32, false)
}

#[test]
#[ignore = "requires two NVIDIA GPUs supporting TF32; opt-in placement regression"]
fn qwen_dual_cuda_tf32() {
    run(Precision::Tf32, true)
}

#[test]
#[ignore = "requires two NVIDIA GPUs supporting BF16; opt-in placement regression"]
fn qwen_dual_cuda_bf16() {
    run(Precision::Bf16, true)
}

#[test]
#[ignore = "requires two NVIDIA GPUs supporting FP16; opt-in placement regression"]
fn qwen_dual_cuda_f16() {
    run(Precision::F16, true)
}

#[test]
#[ignore = "requires two NVIDIA GPUs; measures synchronized Burn copies in both directions"]
fn qwen_cuda_transfer_measurement() {
    if devices() < 2 {
        eprintln!("SKIP CUDA transfer measurement: requires two visible NVIDIA GPUs");
        return;
    }
    const COPIES: usize = 12;
    for (source, destination) in [(0, 1), (1, 0)] {
        let from = Device::cuda(source);
        let to = Device::cuda(destination);
        for elements in [4096usize, 4 * 1024 * 1024] {
            let payload = Tensor::<1>::full([elements], 3.0, (&from, DType::F32));
            from.sync().unwrap();
            let warmup = payload.clone().to_device(&to);
            to.sync().unwrap();
            drop(warmup);
            let mut last = None;
            let now = Instant::now();
            for _ in 0..COPIES {
                last = Some(payload.clone().to_device(&to));
                from.sync().unwrap();
                to.sync().unwrap();
            }
            let elapsed = now.elapsed().as_secs_f64();
            assert!(elapsed.is_finite() && elapsed > 0.0);
            let bytes = elements * size_of::<f32>();
            let copied = last.unwrap().into_data().try_to_vec::<f32>().unwrap();
            assert_eq!(copied.len(), elements);
            assert!(copied.iter().all(|&value| value == 3.0));
            println!(
                "{}",
                serde_json::json!({
                    "event": "cuda_transfer_measured", "source_ordinal": source,
                    "destination_ordinal": destination, "payload_bytes": bytes,
                    "copies": COPIES, "seconds": elapsed,
                    "effective_bytes_per_second": (bytes * COPIES) as f64 / elapsed
                })
            );
        }
    }
    eprintln!("PASS CUDA transfer measurement: synchronized Burn to_device copies");
}
