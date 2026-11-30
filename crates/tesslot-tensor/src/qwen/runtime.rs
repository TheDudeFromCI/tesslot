//! Explicit device placement and compute precision; parameters and optimizer masters stay FP32.

#[cfg(test)]
mod capability_tests {
    use super::*;
    fn budget(target: Target, budget_bytes: u64) -> DeviceBudget {
        DeviceBudget {
            target,
            budget_bytes,
            reserve_bytes: 8,
            workspace_bytes: Some(4),
        }
    }

    #[test]
    fn mixed_cpu_cuda_offload_is_rejected_before_hardware_initialization() {
        let mut plan = Plan::cpu(2, 1024);
        plan.layers[1] = Target::Cuda { index: 0 };
        assert!(
            plan.validate(2)
                .unwrap_err()
                .contains("mixed CPU/CUDA plans are unsupported")
        );
    }

    #[test]
    fn asymmetric_budgets_follow_layer_and_shared_parameter_owners() {
        let first = Target::Cuda { index: 0 };
        let second = Target::Cuda { index: 1 };
        let mut plan = Plan {
            root: second.clone(),
            layers: vec![first.clone(), second.clone(), first.clone()],
            precision: Precision::Bf16,
            parameter_budget_bytes: 128,
            device_budgets: Some(vec![
                budget(second.clone(), 1000),
                budget(first.clone(), 63),
            ]),
        };
        let shapes = BTreeMap::from([
            ("model.layers.0.weight".into(), vec![2]),
            ("model.layers.1.weight".into(), vec![3]),
            ("model.layers.2.weight".into(), vec![3]),
            ("kidra.exchange.out.weight".into(), vec![4]),
            ("model.embed_tokens.weight".into(), vec![5]),
        ]);
        plan.validate(3).unwrap();
        let error = plan.admit(&shapes, true, false).unwrap_err();
        assert!(error.contains("Cuda { index: 0 }"), "{error}");
        assert!(
            error.contains("56 known bytes required, 55 bytes available"),
            "{error}"
        );

        plan.device_budgets.as_mut().unwrap()[1].budget_bytes = 64;
        let estimate = plan.admit(&shapes, true, false).unwrap();
        assert_eq!(estimate[0].target, first);
        assert_eq!(estimate[0].state.weights, 20);
        assert_eq!(estimate[0].known_required_bytes, 56);
        assert_eq!(estimate[1].target, second);
        assert_eq!(estimate[1].state.weights, 48);
        assert_eq!(estimate[1].known_required_bytes, 120);
        assert!(plan.admit(&shapes, true, true).is_err());
        assert_eq!(
            plan.admit(&shapes, false, false).unwrap()[0].known_required_bytes,
            24
        );
    }

    #[test]
    fn device_budgets_require_exactly_one_valid_entry_per_owner() {
        let mut plan = Plan::cpu(1, 1024);
        for entries in [
            vec![],
            vec![budget(Target::Cpu, 20), budget(Target::Cpu, 20)],
            vec![budget(Target::Cuda { index: 0 }, 20)],
        ] {
            plan.device_budgets = Some(entries);
            assert!(plan.validate(1).unwrap_err().contains("exactly one entry"));
        }
        plan.device_budgets = Some(vec![budget(Target::Cpu, 4)]);
        assert!(
            plan.validate(1)
                .unwrap_err()
                .contains("invalid device budget or reserve")
        );
        plan.device_budgets = Some(vec![DeviceBudget {
            workspace_bytes: Some(u64::MAX),
            ..budget(Target::Cpu, 20)
        }]);
        plan.validate(1).unwrap();
        assert!(
            plan.admit(&BTreeMap::from([("p".into(), vec![1])]), true, false)
                .unwrap_err()
                .contains("overflow")
        );
    }

    #[test]
    fn converted_1_7b_single_target_state_is_accounted_per_owner() {
        let mut config = Config::from_json(include_bytes!(
            "../../../../examples/qwen3-1.7b.config.json"
        ))
        .unwrap();
        config.vocab_size = 151947;
        let shapes = echo::shapes(&config, Some(24)).unwrap();
        let plan: Plan = serde_json::from_slice(include_bytes!(
            "../../../../examples/runtime-1.7b-dual-cuda.json"
        ))
        .unwrap();
        plan.validate(config.num_hidden_layers).unwrap();
        let devices = plan.admit(&shapes, true, false).unwrap();
        assert_eq!(
            devices
                .iter()
                .map(|device| device.state.weights)
                .sum::<u64>(),
            6_916_263_936
        );
        assert_eq!(devices[0].known_required_bytes, 8_231_581_696);
        assert_eq!(devices[1].known_required_bytes, 6_896_027_648);
        assert!(devices.iter().all(|device| device.budget.is_none()));
    }
}

use super::*;
use std::collections::BTreeSet;
/// Physical execution target. No implicit CPU offload or unified GPU memory.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Target {
    /// Portable reference backend.
    Cpu,
    /// CUDA ordinal after CUDA_VISIBLE_DEVICES filtering.
    Cuda {
        /// Visible ordinal.
        index: usize,
    },
}
/// GEMM precision. Norms, residual streams, logits, gradients and optimizer masters use FP32.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    /// Strict FP32 baseline: native CPU GEMM, slower multiply/reduce reference on CUDA.
    #[default]
    F32,
    /// Permit CubeCL TF32 tensor-core GEMMs with FP32 storage/accumulation on CUDA.
    Tf32,
    /// NVIDIA BF16 compute (hardware gate required).
    Bf16,
    /// NVIDIA FP16 compute; static unscaled gradients, fail on overflow.
    F16,
}
/// Layer ownership is independent of window identity and checkpoint storage.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Embedding, output and shared exchange parameter owner.
    pub root: Target,
    /// Exactly one device per transformer layer.
    pub layers: Vec<Target>,
    /// Matmul arithmetic policy; TF32/BF16/FP16 require CUDA throughout.
    /// CUDA FP32 is a slower numerical reference, not a production GEMM.
    pub precision: Precision,
    /// Explicit parameter storage budget, per unique physical target.
    /// Excludes activations/gradients/moments; use `estimate` before training.
    pub parameter_budget_bytes: u64,
    /// Optional independent memory caps. Supply one entry per owner when enabled.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_budgets: Option<Vec<DeviceBudget>>,
}
/// Operator-supplied memory allowance for one physical owner in the runtime plan.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeviceBudget {
    /// Same visible ordinal or CPU target as in the layer map.
    pub target: Target,
    /// Device memory available to the job before subtracting its reserve.
    pub budget_bytes: u64,
    /// Headroom to leave unallocated on this owner.
    #[serde(default)]
    pub reserve_bytes: u64,
    /// Extra allowance for activations, workspaces and staging, if supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub workspace_bytes: Option<u64>,
}
impl Plan {
    /// Single CPU owner and full precision.
    pub fn cpu(layers: usize, parameter_budget_bytes: u64) -> Self {
        Self {
            root: Target::Cpu,
            layers: vec![Target::Cpu; layers],
            precision: Precision::F32,
            parameter_budget_bytes,
            device_budgets: None,
        }
    }
    fn targets(&self) -> BTreeSet<&Target> {
        std::iter::once(&self.root).chain(&self.layers).collect()
    }
    fn validate(&self, count: usize) -> Result<(), String> {
        if self.layers.len() != count || self.parameter_budget_bytes == 0 {
            return Err(
                "placement requires exactly one target per layer and a nonzero budget".into(),
            );
        }
        let targets = self.targets();
        if targets.contains(&Target::Cpu) && targets.len() > 1 {
            return Err("mixed CPU/CUDA plans are unsupported: distributed backward requires one compute backend".into());
        }
        if self.precision != Precision::F32 && targets.contains(&Target::Cpu) {
            return Err("TF32/BF16/FP16 matmuls require CUDA; choose FP32 on CPU".into());
        }
        if let Some(budgets) = &self.device_budgets {
            let declared: BTreeSet<_> = budgets.iter().map(|budget| &budget.target).collect();
            if declared != targets || declared.len() != budgets.len() {
                return Err(
                    "device_budgets must contain exactly one entry per runtime owner".into(),
                );
            }
            for budget in budgets {
                if budget.budget_bytes == 0 || budget.reserve_bytes > budget.budget_bytes {
                    return Err(format!(
                        "invalid device budget or reserve for {:?}",
                        budget.target
                    ));
                }
            }
        }
        Ok(())
    }
    fn owner(&self, name: &str) -> &Target {
        name.strip_prefix("model.layers.")
            .and_then(|s| s.split('.').next())
            .and_then(|s| s.parse::<usize>().ok())
            .and_then(|l| self.layers.get(l))
            .unwrap_or(&self.root)
    }
    fn admit(
        &self,
        shapes: &BTreeMap<String, Vec<usize>>,
        training: bool,
        adamw: bool,
    ) -> Result<Vec<DeviceEstimate>, String> {
        let mut weights: BTreeMap<_, (u64, u64)> =
            self.targets().into_iter().map(|t| (t, (0, 0))).collect();
        for (name, shape) in shapes {
            let bytes = shape
                .iter()
                .try_fold(4u64, |n, d| n.checked_mul(*d as u64))
                .ok_or("weight size overflow")?;
            let usage = weights
                .get_mut(self.owner(name))
                .expect("owner comes from plan");
            usage.0 = usage.0.checked_add(bytes).ok_or("weight budget overflow")?;
            usage.1 = usage.1.max(bytes);
        }
        let budgets: BTreeMap<_, _> = self
            .device_budgets
            .iter()
            .flatten()
            .map(|budget| (&budget.target, budget))
            .collect();
        let mut estimates = Vec::with_capacity(weights.len());
        for (target, (weights, largest)) in weights {
            if weights > self.parameter_budget_bytes {
                return Err(format!(
                    "per-device FP32 parameter budget exceeded for {target:?}: {weights} bytes required, {} bytes allowed",
                    self.parameter_budget_bytes
                ));
            }
            let state = Estimate::for_weights(weights, largest, training, adamw)?;
            let budget = budgets.get(target).copied().cloned();
            let workspace = budget.as_ref().and_then(|b| b.workspace_bytes).unwrap_or(0);
            let known_required_bytes = [
                state.gradients,
                state.optimizer,
                state.update_temporaries,
                workspace,
            ]
            .into_iter()
            .try_fold(weights, u64::checked_add)
            .ok_or("device memory estimate overflow")?;
            let estimate = DeviceEstimate {
                target: target.clone(),
                state,
                known_required_bytes,
                budget,
            };
            estimate.check_budget(known_required_bytes)?;
            estimates.push(estimate);
        }
        Ok(estimates)
    }
    fn devices(&self, training: bool) -> Result<BTreeMap<Target, Device>, String> {
        self.targets()
            .into_iter()
            .map(|t| Ok((t.clone(), t.device(training)?)))
            .collect()
    }
}
impl Target {
    fn device(&self, training: bool) -> Result<Device, String> {
        let device = match self {
            Self::Cpu => Device::flex(),
            Self::Cuda { index } => {
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = index;
                    return Err(
                        "CUDA backend unavailable; compile tesslot-tensor with feature cuda".into(),
                    );
                }
                #[cfg(feature = "cuda")]
                {
                    let output = std::process::Command::new("nvidia-smi")
                        .args(["--query-gpu=index", "--format=csv,noheader"])
                        .output()
                        .map_err(|_| "NVIDIA discovery unavailable")?;
                    if !output.status.success() {
                        return Err("NVIDIA driver discovery failed".into());
                    }
                    let count = String::from_utf8_lossy(&output.stdout)
                        .lines()
                        .filter(|l| !l.trim().is_empty())
                        .count();
                    let visible = match std::env::var("CUDA_VISIBLE_DEVICES") {
                        Ok(v) if v.trim().is_empty() || v.trim() == "-1" => 0,
                        Ok(v) => count.min(v.split(',').count()),
                        Err(_) => count,
                    };
                    if *index >= visible {
                        return Err(format!(
                            "CUDA ordinal {index} unavailable ({visible} visible devices)"
                        ));
                    }
                    Device::cuda(*index)
                }
            }
        };
        Ok(if training { device.autodiff() } else { device })
    }
}
/// Persistent-state estimate; explicitly excludes sequence-dependent activations and allocator buffers.
#[derive(Debug, Default, Serialize)]
pub struct Estimate {
    /// FP32 trainable weights.
    pub weights: u64,
    /// Full parameter gradients.
    pub gradients: u64,
    /// Two FP32 AdamW moments (zero for SGD/inference).
    pub optimizer: u64,
    /// SGD's largest candidate weight per owner, or conservative AdamW candidate state.
    pub update_temporaries: u64,
}
impl Estimate {
    fn for_weights(
        weights: u64,
        largest: u64,
        training: bool,
        adamw: bool,
    ) -> Result<Self, String> {
        let scaled = |copies| {
            weights
                .checked_mul(copies)
                .ok_or("device memory estimate overflow")
        };
        Ok(Self {
            weights,
            gradients: scaled(u64::from(training))?,
            optimizer: scaled(if adamw { 2 } else { 0 })?,
            update_temporaries: if !training {
                0
            } else if adamw {
                scaled(3)?
            } else {
                largest
            },
        })
    }
}
/// Known state and any supplied overhead allowance for an individual runtime owner.
#[derive(Debug, Serialize)]
pub struct DeviceEstimate {
    /// Physical owner in the plan's visible-device namespace.
    pub target: Target,
    /// Estimated FP32 model and update state.
    pub state: Estimate,
    /// Sum of the state and supplied workspace allowance, excluding the reserve.
    pub known_required_bytes: u64,
    /// Operator-provided cap and allowances, if configured.
    pub budget: Option<DeviceBudget>,
}
impl DeviceEstimate {
    fn check_budget(&self, known_bytes: u64) -> Result<(), String> {
        if let Some(budget) = &self.budget {
            let allowed = budget.budget_bytes - budget.reserve_bytes;
            if known_bytes > allowed {
                return Err(format!(
                    "device memory budget exceeded for {:?}: {known_bytes} known bytes required, {allowed} bytes available after reserve",
                    self.target
                ));
            }
        }
        Ok(())
    }
}
impl Model {
    /// Load already validated named tensors without tiny-demo dimensional caps.
    /// The caller supplies a memory budget and placement; no weights are downloaded.
    pub fn from_tensors(
        config: Config,
        weights: Tensors,
        windows: Option<usize>,
        training: bool,
        plan: Plan,
    ) -> Result<Self, String> {
        config.validate()?;
        plan.validate(config.num_hidden_layers)?;
        let expected = echo::shapes(&config, windows)?;
        if weights.keys().ne(expected.keys())
            || weights.iter().any(|(n, (s, v))| {
                *s != expected[n]
                    || v.len() != s.iter().product::<usize>()
                    || v.iter().any(|x| !x.is_finite())
            })
        {
            return Err(
                "tensor names, shapes or finite payloads disagree with executable architecture"
                    .into(),
            );
        }
        plan.admit(&expected, training, false)?;
        let devices = plan.devices(training)?;
        let device = devices[&plan.root].clone();
        let mut model = Self {
            id: crate::NEXT_MODEL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            config,
            parameters: BTreeMap::new(),
            device,
            training,
            checkpoint_identity: None,
            exchange_windows: windows,
            corpus: None,
            remix: None,
            adam: None,
            step: 0,
            learning_rate: 0.2,
            plan: plan.clone(),
        };
        for (name, (shape, values)) in weights {
            let dims = if shape.len() == 1 {
                [1, shape[0]]
            } else {
                [shape[0], shape[1]]
            };
            let owner = devices[plan.owner(&name)].clone();
            let p = T::from_data(TensorData::new(values, dims), (&owner, DType::F32));
            model
                .parameters
                .insert(name, if training { p.require_grad() } else { p });
        }
        Ok(model)
    }
    /// Relocate masters and optimizer moments together. Invalidate existing caches.
    /// Call only between optimizer updates; no graph is retained by the model itself.
    pub fn configure_runtime(&mut self, plan: Plan) -> Result<(), String> {
        plan.validate(self.config.num_hidden_layers)?;
        self.runtime_estimate(&plan, self.adam.is_some())?;
        let devices = plan.devices(self.training)?;
        let owners = self
            .parameters
            .keys()
            .map(|n| (n.clone(), devices[plan.owner(n)].clone()))
            .collect::<BTreeMap<_, _>>();
        self.parameters = self
            .parameters
            .iter()
            .map(|(n, p)| {
                let p = p.clone().to_device(&owners[n]).detach();
                (n.clone(), if self.training { p.require_grad() } else { p })
            })
            .collect();
        if let Some(adam) = &mut self.adam {
            for (n, (m, v)) in &mut adam.moments {
                *m = m.clone().to_device(&owners[n]);
                *v = v.clone().to_device(&owners[n]);
            }
        }
        self.device = devices[&plan.root].clone();
        self.plan = plan;
        self.id = crate::NEXT_MODEL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    /// Estimate persistent training state before execution, without pretending activations are known.
    pub fn estimate(&self) -> Estimate {
        let mut total = Estimate::default();
        for device in self
            .estimate_by_device()
            .expect("allocated model passed admission")
        {
            total.weights += device.state.weights;
            total.gradients += device.state.gradients;
            total.optimizer += device.state.optimizer;
            total.update_temporaries += device.state.update_temporaries;
        }
        total
    }
    /// Report known per-owner state for the current optimizer and runtime plan.
    pub fn estimate_by_device(&self) -> Result<Vec<DeviceEstimate>, String> {
        self.runtime_estimate(&self.plan, self.adam.is_some())
    }
    pub(super) fn check_remix_accumulator_budget(&self) -> Result<(), String> {
        if self.adam.is_none() {
            for estimate in self.estimate_by_device()? {
                let known_bytes = estimate
                    .known_required_bytes
                    .checked_add(estimate.state.gradients)
                    .ok_or("device memory estimate overflow")?;
                estimate
                    .check_budget(known_bytes)
                    .map_err(|error| format!("multi-target replay: {error}"))?;
            }
        }
        Ok(())
    }
    pub(super) fn runtime_estimate(
        &self,
        plan: &Plan,
        adamw: bool,
    ) -> Result<Vec<DeviceEstimate>, String> {
        plan.admit(
            &echo::shapes(&self.config, self.exchange_windows)?,
            self.training,
            adamw,
        )
    }
    pub(super) fn layer_device(&self, layer: usize) -> Device {
        self.parameters[&format!("model.layers.{layer}.input_layernorm.weight")].device()
    }
    pub(super) fn matmul(&self, x: T, y: T) -> T {
        match self.plan.precision {
            Precision::F32 if self.plan.root == Target::Cpu => x.matmul(y),
            Precision::F32 => crate::matmul::reference_f32(x, y)
                .expect("validated FP32 model operands and placement"),
            Precision::Tf32 => x.matmul(y),
            Precision::Bf16 => x
                .cast(DType::BF16)
                .matmul(y.cast(DType::BF16))
                .cast(DType::F32),
            Precision::F16 => x
                .cast(DType::F16)
                .matmul(y.cast(DType::F16))
                .cast(DType::F32),
        }
    }
}
