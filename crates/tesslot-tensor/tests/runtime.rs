//! Ordinary metadata tests avoid running full forward/backward experiments.
use tesslot_model::qwen::Config;
use tesslot_tensor::qwen::{
    Model,
    runtime::{DeviceBudget, Plan, Precision, Target},
};
#[test]
fn placement_budget_and_capability_errors_are_actionable() {
    let mut model = Model::demo(false).unwrap();
    assert!(
        model
            .configure_runtime(Plan::cpu(2, 65536))
            .unwrap_err()
            .contains("one target per layer")
    );
    assert!(
        model
            .configure_runtime(Plan::cpu(1, 1))
            .unwrap_err()
            .contains("budget")
    );
    let mut plan = Plan::cpu(1, 65536);
    plan.precision = Precision::Bf16;
    assert!(
        model
            .configure_runtime(plan)
            .unwrap_err()
            .contains("require CUDA")
    );
    let mut tf32 = Plan::cpu(1, 65536);
    tf32.precision = Precision::Tf32;
    assert!(
        model
            .configure_runtime(tf32)
            .unwrap_err()
            .contains("require CUDA")
    );
    #[cfg(not(feature = "cuda"))]
    {
        let plan = Plan {
            root: tesslot_tensor::qwen::runtime::Target::Cuda { index: 0 },
            layers: vec![tesslot_tensor::qwen::runtime::Target::Cuda { index: 0 }],
            precision: Precision::F32,
            parameter_budget_bytes: 65536,
            device_budgets: None,
        };
        assert!(
            model
                .configure_runtime(plan)
                .unwrap_err()
                .contains("compile")
        );
    }
    let mixed = Plan {
        root: tesslot_tensor::qwen::runtime::Target::Cpu,
        layers: vec![tesslot_tensor::qwen::runtime::Target::Cuda { index: 0 }],
        precision: Precision::F32,
        parameter_budget_bytes: 65536,
        device_budgets: None,
    };
    assert!(
        model
            .configure_runtime(mixed)
            .unwrap_err()
            .contains("mixed CPU/CUDA")
    );
    assert_eq!(model.estimate().weights, 5184 * 4);
}
#[test]
fn explicit_budget_loader_accepts_dimensions_above_toy_limits() {
    let mut c =
        Config::from_json(include_bytes!("../../../fixtures/tiny-qwen/config.json")).unwrap();
    c.head_dim = 128;
    c.num_attention_heads = 2;
    c.num_key_value_heads = 1;
    c.hidden_size = 80;
    c.intermediate_size = 160;
    c.vocab_size = 300;
    c.max_position_embeddings = 32768;
    let weights = tesslot_artifacts::qwen::random_source(&c, 42, 1024 * 1024).unwrap();
    let model = Model::from_tensors(c, weights, None, false, Plan::cpu(1, 1024 * 1024)).unwrap();
    assert!(model.estimate().weights > 65536);
    let temp = tempfile::tempdir().unwrap();
    assert!(
        model
            .save(&temp.path().join("unbound"))
            .unwrap_err()
            .contains("tokenizer identity")
    );
}

#[test]
fn selecting_adamw_and_relocating_use_the_same_budget_before_changing_state() {
    let identity =
        serde_json::from_str(include_str!("../../../fixtures/tokenizer-identity.json")).unwrap();
    let mut model = Model::remix_demo(identity, 7, 42, true).unwrap();
    let weights = model.estimate().weights;
    let mut plan = Plan::cpu(1, 65536);
    plan.device_budgets = Some(vec![DeviceBudget {
        target: Target::Cpu,
        budget_bytes: 3 * weights,
        reserve_bytes: 0,
        workspace_bytes: None,
    }]);
    model.configure_runtime(plan.clone()).unwrap();
    let estimate = &model.estimate_by_device().unwrap()[0];
    assert!(estimate.state.update_temporaries < weights);
    assert_eq!(
        estimate.known_required_bytes,
        2 * weights + estimate.state.update_temporaries
    );
    let rate = model.learning_rate;
    let error = model.enable_adamw(Default::default(), 0.001).unwrap_err();
    assert!(error.contains("device memory budget exceeded"), "{error}");
    assert_eq!(model.optimizer_id(), "sgd-no-momentum/1");
    assert_eq!(model.learning_rate, rate);

    model.configure_runtime(Plan::cpu(1, 65536)).unwrap();
    model.enable_adamw(Default::default(), 0.001).unwrap();
    let error = model.configure_runtime(plan).unwrap_err();
    assert!(error.contains("device memory budget exceeded"), "{error}");
    assert_eq!(model.optimizer_id(), "adamw-f32/1");
    let estimate = &model.estimate_by_device().unwrap()[0];
    assert_eq!(estimate.known_required_bytes, 7 * weights);
    assert!(estimate.budget.is_none());
}

#[test]
fn multi_target_replay_checks_its_extra_gradient_storage_before_updating() {
    let identity = serde_json::from_str::<tesslot_dataset::TokenizerIdentity>(include_str!(
        "../../../fixtures/tokenizer-identity.json"
    ))
    .unwrap();
    let mut model = Model::remix_demo(identity.clone(), 7, 42, true).unwrap();
    let sample = tesslot_dataset::Reader::new(
        std::io::Cursor::new(include_bytes!("../../../fixtures/autograd.jsonl")),
        identity,
        tesslot_dataset::Limits::default(),
    )
    .unwrap()
    .next()
    .unwrap()
    .unwrap();
    assert!(
        sample
            .rows
            .iter()
            .filter(|row| row.loss_weight > 0.0)
            .count()
            > 1
    );
    let mut plan = Plan::cpu(1, 65536);
    plan.device_budgets = Some(vec![DeviceBudget {
        target: Target::Cpu,
        budget_bytes: model.estimate_by_device().unwrap()[0].known_required_bytes,
        reserve_bytes: 0,
        workspace_bytes: None,
    }]);
    model.configure_runtime(plan).unwrap();
    let error = model.train_remix_recomputed(&sample).unwrap_err();
    assert!(
        error.contains("multi-target replay: device memory budget exceeded"),
        "{error}"
    );
    assert_eq!(model.step, 0);
    assert_eq!(model.remix_state().unwrap().completed_samples, 0);
    assert_eq!(model.train_remix_step(&sample).unwrap().step, 1);
}

#[test]
#[ignore = "opt-in forward, causality and all-parameter backward above the tiny demo dimensions"]
fn head_128_and_nonstandard_projection_width_execute_and_train() {
    let mut config =
        Config::from_json(include_bytes!("../../../fixtures/tiny-qwen/config.json")).unwrap();
    config.head_dim = 128;
    config.hidden_size = 80;
    config.num_attention_heads = 2;
    config.num_key_value_heads = 1;
    config.intermediate_size = 160;
    config.vocab_size = 300;
    config.max_position_embeddings = 32768;
    let weights = tesslot_artifacts::qwen::random_source(&config, 42, 1024 * 1024).unwrap();
    let mut model =
        Model::from_tensors(config, weights, None, true, Plan::cpu(1, 1024 * 1024)).unwrap();
    let values = |x: burn_tensor::Tensor<2>| x.into_data().try_to_vec::<f32>().unwrap();
    let a = values(model.forward(&[0, 97]).unwrap().slice([0..1, 0..300]));
    let b = values(model.forward(&[0, 98]).unwrap().slice([0..1, 0..300]));
    assert_eq!(a, b);
    let initial = model.evaluate(&[0, 97], &[97, 98]).unwrap();
    model.learning_rate = 0.02;
    let metrics = model.train_step(&[0, 97], &[97, 98]).unwrap();
    assert!(metrics.gradient_norm.is_finite() && metrics.gradient_norm > 0.0);
    assert!(model.evaluate(&[0, 97], &[97, 98]).unwrap() < initial);
}
