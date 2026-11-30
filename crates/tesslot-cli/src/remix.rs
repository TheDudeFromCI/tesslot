//! Command line adapter for the shared native Remix trainer.
use clap::{Args, ValueEnum};
use std::path::PathBuf;
use tesslot_train::remix::{self, LocalInput, Observer, Result};

#[derive(Clone, Copy, ValueEnum)]
enum Optimizer {
    Adamw,
    Sgd,
}

#[derive(Args)]
pub(crate) struct Options {
    /// Native kidra-token-chunk/1 JSONL, never flattened into chat examples.
    export: PathBuf,
    /// Real tokenizer.json; normalized fingerprint must match every exported sample.
    #[arg(long)]
    tokenizer_file: PathBuf,
    /// New atomic checkpoint directory; existing directories are never overwritten.
    #[arg(
        long,
        required_unless_present = "no_checkpoint",
        conflicts_with = "no_checkpoint"
    )]
    output: Option<PathBuf>,
    /// Publish an intermediate checkpoint at every Nth total update before the final output.
    #[arg(long, requires = "output")]
    checkpoint_every: Option<u64>,
    /// Explicitly discard updated weights after this diagnostic; no checkpoint is published.
    #[arg(long)]
    no_checkpoint: bool,
    /// Additional whole-trajectory optimizer updates.
    #[arg(long, default_value_t = 20)]
    steps: usize,
    /// Slot capacity for fresh synthetic initialization (default 7).
    #[arg(long, conflicts_with = "resume")]
    windows: Option<usize>,
    /// Seed for fresh synthetic initialization (default 42).
    #[arg(long, conflicts_with = "resume")]
    seed: Option<u64>,
    /// Restore weights, AdamW and dataset cursor instead of starting a new model.
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Exact target-prefix replay; extra compute, no chunk-gradient truncation.
    #[arg(long)]
    recompute: bool,
    /// Optimizer for a fresh run (default AdamW); resume preserves and checks the saved choice.
    #[arg(long, value_enum)]
    optimizer: Option<Optimizer>,
    /// Fresh-run rate (AdamW default 0.003, SGD default 0.0001); resume must match exactly.
    #[arg(long)]
    learning_rate: Option<f32>,
    /// Exactly one effective target per trajectory; avoid a redundant full gradient accumulator.
    #[arg(long, conflicts_with = "recompute")]
    single_target: bool,
    /// Disjoint native trajectories evaluated before/after training without updates or data rebinding.
    #[arg(long)]
    validation_export: Option<PathBuf>,
}
#[derive(Args)]
pub(crate) struct LocalOptions {
    #[command(flatten)]
    training: Options,
    /// Complete convert-pretrained output; required for a fresh local-model experiment.
    #[arg(long,required_unless_present="resume",conflicts_with_all=["resume","windows","seed"])]
    pretrained: Option<PathBuf>,
    /// Explicit device placement/compute precision JSON. Defaults to CPU FP32.
    #[arg(long)]
    runtime: Option<PathBuf>,
    /// Explicit checkpoint and FP32 import budget; larger models require raising this.
    #[arg(long, default_value_t = 134217728)]
    max_bytes: usize,
}
struct Stdout;

impl Observer for Stdout {
    fn event(&mut self, event: serde_json::Value) {
        println!("{event}");
    }
}

impl From<Options> for remix::Options {
    fn from(options: Options) -> Self {
        Self {
            export: options.export,
            tokenizer_file: options.tokenizer_file,
            output: options.output,
            checkpoint_every: options.checkpoint_every,
            steps: options.steps,
            windows: options.windows,
            seed: options.seed,
            resume: options.resume,
            recompute: options.recompute,
            optimizer: options.optimizer.map(|optimizer| match optimizer {
                Optimizer::Adamw => remix::Optimizer::Adamw,
                Optimizer::Sgd => remix::Optimizer::Sgd,
            }),
            learning_rate: options.learning_rate,
            single_target: options.single_target,
            validation_export: options.validation_export,
        }
    }
}

pub(crate) fn run(options: Options) -> Result<()> {
    remix::run(options.into(), None, &mut Stdout)
}

pub(crate) fn run_local(options: LocalOptions) -> Result<()> {
    remix::run(
        options.training.into(),
        Some(LocalInput {
            pretrained: options.pretrained,
            runtime: options.runtime,
            max_bytes: options.max_bytes,
        }),
        &mut Stdout,
    )
}
