//! Native trajectory trainer: synthetic CPU initialization or explicit local model/runtime.
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};
use tesslot_artifacts::NativeTokenizer;
use tesslot_dataset::{Limits, Reader, TokenizerIdentity};
use tesslot_tensor::qwen::{Model, remix::MAX_ROWS};
/// Errors from native Remix training or a boundary observer.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const FILE_LIMIT: u64 = 64 * 1024 * 1024;
/// Full-parameter optimizer for a native Remix run.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Optimizer {
    /// Transactional FP32 AdamW.
    Adamw,
    /// SGD without momentum.
    Sgd,
}
impl Optimizer {
    fn id(self) -> &'static str {
        match self {
            Self::Adamw => "adamw-f32/1",
            Self::Sgd => "sgd-no-momentum/1",
        }
    }
}
/// Options shared by foreground and managed Remix runs.
pub struct Options {
    /// Native kidra-token-chunk/1 JSONL, never flattened into chat examples.
    pub export: PathBuf,
    /// Real tokenizer.json; normalized fingerprint must match every exported sample.
    pub tokenizer_file: PathBuf,
    /// New atomic checkpoint directory; existing directories are never overwritten.
    pub output: Option<PathBuf>,
    /// Publish an intermediate checkpoint at every Nth total update before the final output.
    pub checkpoint_every: Option<u64>,
    /// Additional whole-trajectory optimizer updates.
    pub steps: usize,
    /// Slot capacity for fresh synthetic initialization (default 7).
    pub windows: Option<usize>,
    /// Seed for fresh synthetic initialization (default 42).
    pub seed: Option<u64>,
    /// Restore weights, AdamW and dataset cursor instead of starting a new model.
    pub resume: Option<PathBuf>,
    /// Exact target-prefix replay; extra compute, no chunk-gradient truncation.
    pub recompute: bool,
    /// Optimizer for a fresh run (default AdamW); resume preserves and checks the saved choice.
    pub optimizer: Option<Optimizer>,
    /// Fresh-run rate (AdamW default 0.003, SGD default 0.0001); resume must match exactly.
    pub learning_rate: Option<f32>,
    /// Exactly one effective target per trajectory; avoid a redundant full gradient accumulator.
    pub single_target: bool,
    /// Disjoint native trajectories evaluated before/after training without updates or data rebinding.
    pub validation_export: Option<PathBuf>,
}

/// Optional source checkpoint, runtime plan and artifact budget for a local run.
pub struct LocalInput {
    /// Converted artifact for a fresh job.
    pub pretrained: Option<PathBuf>,
    /// Optional operator-selected runtime plan. Defaults to CPU FP32.
    pub runtime: Option<PathBuf>,
    /// Maximum decoded checkpoint or import bytes.
    pub max_bytes: usize,
}

/// Receives training events and controls execution at committed optimizer boundaries.
pub trait Observer {
    /// Report an update, evaluation, or checkpoint event.
    fn event(&mut self, _event: serde_json::Value) {}

    /// Return false to end early. The save callback verifies the dataset and publishes an atomic checkpoint.
    fn boundary(
        &mut self,
        _step: u64,
        _finished: bool,
        _save: &dyn Fn(&Path) -> Result<()>,
    ) -> Result<bool> {
        Ok(true)
    }
}

fn fingerprint(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0u8; 8192];
    let mut bytes = 0u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        bytes += n as u64;
        if bytes > FILE_LIMIT {
            return Err("CPU reference export exceeds 64 MiB limit".into());
        }
        hash.update(&buffer[..n]);
    }
    Ok(format!("{:x}", hash.finalize()))
}
fn reader(path: &Path, identity: TokenizerIdentity) -> Result<Reader<BufReader<File>>> {
    Ok(Reader::new(
        BufReader::new(File::open(path)?),
        identity,
        Limits {
            line_bytes: 8 * 1024 * 1024,
            sample_rows: MAX_ROWS,
            window_slots: 64,
        },
    )?)
}

fn check_export_unchanged(export: &Path, expected_hash: &str) -> Result<()> {
    if fingerprint(export)? != expected_hash {
        return Err("training export changed; refusing to publish a checkpoint".into());
    }
    Ok(())
}

fn save_checkpoint(model: &Model, output: &Path) -> Result<()> {
    eprintln!(
        "{}",
        serde_json::json!({"phase":"saving_training_checkpoint","step":model.step})
    );
    model.save(output)?;
    eprintln!(
        "{}",
        serde_json::json!({"phase":"training_checkpoint_saved","step":model.step})
    );
    Ok(())
}

/// Run the native trainer to its step target or until the observer ends it.
pub fn run(options: Options, local: Option<LocalInput>, observer: &mut dyn Observer) -> Result<()> {
    if !(1..=4000).contains(&options.steps) {
        return Err("use 1..4000 complete-trajectory updates".into());
    }
    if options.checkpoint_every == Some(0) {
        return Err("checkpoint interval must be positive".into());
    }
    if options
        .learning_rate
        .is_some_and(|rate| !rate.is_finite() || rate <= 0.0)
    {
        return Err("learning rate must be positive and finite".into());
    }
    if let Some(output) = &options.output {
        if output.exists() {
            return Err("checkpoint destination exists; choose a new directory".into());
        }
        let parent = output
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if !parent.is_dir() {
            return Err(
                "checkpoint parent directory does not exist; create it before training".into(),
            );
        }
    }
    let mut bytes = Vec::new();
    File::open(&options.tokenizer_file)?
        .take(FILE_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    let controls = if local.is_some() {
        ["<|kidra_bos|>", "<|kidra_eos|>", "<|kidra_noop|>"]
    } else {
        ["<|bos|>", "<|eos|>", "<|noop|>"]
    };
    let tokenizer = NativeTokenizer::from_bytes(&bytes, controls[0], controls[1], controls[2])?;
    let identity = tokenizer.identity().clone();
    eprintln!(
        "{}",
        serde_json::json!({"phase":"loading_training_model","resume":options.resume.is_some()})
    );
    let mut model = if let Some(path) = &options.resume {
        let model = Model::restore_with_budget(
            path,
            true,
            local
                .as_ref()
                .map(|input| input.max_bytes)
                .unwrap_or(2 * 1024 * 1024),
        )?;
        let state = model
            .remix_state()
            .ok_or("resume requires a Qwen/Remix checkpoint")?;
        if state.tokenizer.sha256 != identity.sha256
            || state.tokenizer.vocab_size != identity.vocab_size
            || state.tokenizer.special_tokens != identity.special_tokens
            || options
                .optimizer
                .is_some_and(|o| o.id() != model.optimizer_id())
            || options
                .learning_rate
                .is_some_and(|r| r.to_bits() != model.learning_rate.to_bits())
        {
            return Err(
                "checkpoint tokenizer, optimizer or learning rate does not match this trainer"
                    .into(),
            );
        }
        model
    } else if let Some(input) = &local {
        let path = input
            .pretrained
            .as_ref()
            .ok_or("missing pretrained model")?;
        let config =
            tesslot_model::qwen::Config::from_json(&std::fs::read(path.join("config.json"))?)
                .map_err(std::io::Error::other)?;
        let plan = match &input.runtime {
            Some(p) => serde_json::from_slice(&std::fs::read(p)?)?,
            None => tesslot_tensor::qwen::runtime::Plan::cpu(
                config.num_hidden_layers,
                input.max_bytes as u64,
            ),
        };
        Model::from_pretrained(path, true, plan, input.max_bytes)?
    } else {
        Model::remix_demo(
            identity.clone(),
            options.windows.unwrap_or(7),
            options.seed.unwrap_or(42),
            true,
        )?
    };
    if options.resume.is_none() {
        let optimizer = options.optimizer.unwrap_or(Optimizer::Adamw);
        let rate = options.learning_rate.unwrap_or(match optimizer {
            Optimizer::Adamw => 0.003,
            Optimizer::Sgd => 0.0001,
        });
        match optimizer {
            Optimizer::Adamw => model.enable_adamw(Default::default(), rate)?,
            Optimizer::Sgd => model.learning_rate = rate,
        }
    }
    let state = model.remix_state().ok_or("missing Remix state")?;
    if state.tokenizer.sha256 != identity.sha256
        || state.tokenizer.vocab_size != identity.vocab_size
        || state.tokenizer.special_tokens != identity.special_tokens
    {
        return Err("supplied tokenizer differs from converted model".into());
    }
    if options.resume.is_some()
        && let Some(path) = local.as_ref().and_then(|input| input.runtime.as_ref())
    {
        model.configure_runtime(serde_json::from_slice(&std::fs::read(path)?)?)?;
    }
    if local.is_some() {
        observer.event(serde_json::json!({
            "event": "persistent_state_estimate",
            "bytes": model.estimate(),
            "devices": model.estimate_by_device()?,
            "excludes": "activation, recomputation, workspace, allocator, transfer and staging overhead beyond any supplied device allowance"
        }));
    }
    let final_step = model
        .step
        .checked_add(options.steps as u64)
        .ok_or("training step overflow")?;
    let mut intermediate = BTreeMap::new();
    if let (Some(output), Some(interval)) = (&options.output, options.checkpoint_every) {
        let name = output
            .file_name()
            .ok_or("checkpoint output must name a directory")?;
        for step in (model.step + 1..final_step).filter(|step| step.is_multiple_of(interval)) {
            let mut checkpoint_name = name.to_os_string();
            checkpoint_name.push(format!(".step-{step}"));
            let path = output.with_file_name(checkpoint_name);
            match path.symlink_metadata() {
                Ok(_) => {
                    return Err(format!("checkpoint destination exists: {}", path.display()).into());
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
                Err(error) => return Err(error.into()),
            }
            intermediate.insert(step, path);
        }
    }
    let hash = fingerprint(&options.export)?;
    model.bind_remix_dataset(hash.clone())?;
    // Validate the entire file, including suffixes not reached in this invocation,
    // before allowing even the first optimizer update. Memory stays sample-bounded.
    let mut count = 0u64;
    let mut training_ids = BTreeSet::new();
    for sample in reader(&options.export, identity.clone())? {
        let sample = sample?;
        model.validate_remix_sample(&sample)?;
        if !sample.rows.iter().any(|r| r.loss_weight > 0.0) {
            return Err("sample has no effective training targets".into());
        }
        if options.single_target && sample.rows.iter().filter(|r| r.loss_weight > 0.0).count() != 1
        {
            return Err(
                "single-target training requires exactly one effective target per sample".into(),
            );
        }
        count += 1;
        training_ids.insert(sample.metadata.trajectory_uuid.clone());
    }
    if count == 0 {
        return Err("export contains no complete samples".into());
    }
    if fingerprint(&options.export)? != hash {
        return Err("export changed during preflight".into());
    }
    let validation_hash = if let Some(path) = &options.validation_export {
        let hash = fingerprint(path)?;
        let mut count = 0;
        let mut validation_ids = BTreeSet::new();
        for sample in reader(path, identity.clone())? {
            let sample = sample?;
            model.validate_remix_sample(&sample)?;
            if !sample.rows.iter().any(|r| r.loss_weight > 0.0)
                || training_ids.contains(&sample.metadata.trajectory_uuid)
                || !validation_ids.insert(sample.metadata.trajectory_uuid.clone())
            {
                return Err(
                    "validation needs unique, positive-weight trajectories disjoint from training"
                        .into(),
                );
            }
            count += 1;
        }
        if count == 0 || fingerprint(path)? != hash {
            return Err("validation export is empty or changed".into());
        }
        evaluate(
            &model,
            path,
            identity.clone(),
            "before_training",
            &hash,
            observer,
        )?;
        Some(hash)
    } else {
        None
    };
    if !observe_boundary(&options.export, &hash, &model, false, observer)? {
        return Ok(());
    }
    let mut skip = model
        .remix_state()
        .ok_or("missing Remix state")?
        .completed_samples
        % count;
    let mut remaining = options.steps;
    while remaining > 0 {
        let mut progressed = false;
        for (index, sample) in reader(&options.export, identity.clone())?.enumerate() {
            let sample = sample?;
            if (index as u64) < skip {
                continue;
            }
            eprintln!(
                "{}",
                serde_json::json!({"phase":"training_update_start","step":model.step+1})
            );
            let metric = if options.single_target {
                model.train_remix_single_target(&sample)?
            } else if options.recompute {
                model.train_remix_recomputed(&sample)?
            } else {
                model.train_remix_step(&sample)?
            };
            eprintln!(
                "{}",
                serde_json::json!({"phase":"training_update_committed","step":model.step})
            );
            progressed = true;
            observer.event(
                serde_json::json!({"event":"optimizer_updated","sample_id":sample.metadata.sample_id,"trajectory_uuid":sample.metadata.trajectory_uuid,"chunks":sample.chunk_ends.len(),"effective_target_weight":sample.rows.iter().map(|r|r.loss_weight).sum::<f64>(),"metrics":metric})
                );
            if let Some(path) = intermediate.get(&model.step) {
                check_export_unchanged(&options.export, &hash)?;
                save_checkpoint(&model, path)?;
                observer.event(
                    serde_json::json!({"event":"intermediate_checkpoint_saved","path":path.to_string_lossy(),"step":model.step})
                    );
            }
            remaining -= 1;
            if remaining == 0 {
                break;
            }
            if !observe_boundary(&options.export, &hash, &model, false, observer)? {
                return Ok(());
            }
        }
        if !progressed {
            return Err("export changed or resumed sample disappeared during training".into());
        }
        skip = 0;
    }
    check_export_unchanged(&options.export, &hash)?;
    if let (Some(path), Some(hash)) = (&options.validation_export, &validation_hash) {
        if fingerprint(path)? != *hash {
            return Err("validation export changed during training".into());
        }
        evaluate(
            &model,
            path,
            identity.clone(),
            "after_training",
            hash,
            observer,
        )?;
        if fingerprint(path)? != *hash {
            return Err("validation export changed during evaluation".into());
        }
    }
    let final_loss = if options.single_target && count == 1 {
        let sample = reader(&options.export, identity)?
            .next()
            .ok_or("missing evaluation sample")??;
        Some(model.evaluate_remix_single_target(&sample)?)
    } else {
        None
    };
    check_export_unchanged(&options.export, &hash)?;
    if let Some(output) = &options.output {
        save_checkpoint(&model, output)?;
    }
    observe_boundary(&options.export, &hash, &model, true, observer)?;
    observer.event(
        serde_json::json!({"event":if options.output.is_some(){"checkpoint_saved"}else{"training_completed"},"path":options.output.as_ref().map(|p|p.to_string_lossy()),"trained_weights_saved":options.output.is_some(),"step":model.step,"dataset_samples":count,"mode":"full_parameter_full_trajectory","state":model.remix_state(),"optimizer":model.optimizer_id(),"learning_rate":model.learning_rate,"recomputation":options.recompute,"single_target":options.single_target,"final_single_target_loss":final_loss,"runtime":if local.is_some(){"explicit_plan_or_cpu_default"}else{"cpu_fp32"}})
        );
    Ok(())
}

fn observe_boundary(
    export: &Path,
    hash: &str,
    model: &Model,
    finished: bool,
    observer: &mut dyn Observer,
) -> Result<bool> {
    observer.boundary(model.step, finished, &|path| {
        check_export_unchanged(export, hash)?;
        save_checkpoint(model, path)
    })
}

fn evaluate(
    model: &Model,
    path: &Path,
    identity: TokenizerIdentity,
    phase: &str,
    hash: &str,
    observer: &mut dyn Observer,
) -> Result<()> {
    let mut numerator = 0.0_f64;
    let mut weight = 0.0_f64;
    let mut samples = 0;
    let mut targets = 0;
    eprintln!(
        "{}",
        serde_json::json!({"phase":"validation_started","when":phase,"step":model.step})
    );
    for sample in reader(path, identity)? {
        let sample = sample?;
        let effective = sample.rows.iter().map(|r| r.loss_weight).sum::<f64>();
        numerator += f64::from(model.evaluate_remix_recomputed(&sample)?) * effective.max(1.0);
        weight += effective;
        targets += sample.rows.iter().filter(|r| r.loss_weight > 0.0).count();
        samples += 1;
    }
    let loss = numerator / weight.max(1.0);
    if samples == 0 || !loss.is_finite() {
        return Err("nonfinite or empty validation".into());
    }
    observer.event(
        serde_json::json!({"event":"validation_evaluated","when":phase,"step":model.step,"loss":loss,"effective_weight":weight,"samples":samples,"targets":targets,"dataset_sha256":hash})
        );
    eprintln!(
        "{}",
        serde_json::json!({"phase":"validation_completed","when":phase,"step":model.step,"loss":loss})
    );
    Ok(())
}
