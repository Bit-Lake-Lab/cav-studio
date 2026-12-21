//! Writes JSON fixtures of every cav-studio-proto type, serialized by serde, one file per type
//! (an array of samples covering every enum variant and both sides of every Option).
use cav_studio_proto::*;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

fn write<T: Serialize>(dir: &Path, name: &str, samples: &[T]) {
    let json = serde_json::to_string_pretty(samples).unwrap();
    std::fs::write(dir.join(format!("{name}.json")), json + "\n").unwrap();
}

fn sample_system(t: i64) -> SystemSample {
    SystemSample { cpu_pct: 37.5, mem_used_bytes: 2_147_483_648, mem_total_bytes: 8_589_934_592, load1: Some(1.25), t }
}

fn hardware() -> Hardware {
    Hardware {
        os: "linux".into(),
        arch: "x86_64".into(),
        hostname: "agent-1".into(),
        cpus: 8,
        mem_total_bytes: 8_589_934_592,
        gpus: vec![Gpu { name: "RTX 3060".into(), vendor: "nvidia".into(), mem_bytes: Some(12_884_901_888) }, Gpu { name: "iGPU".into(), vendor: "intel".into(), mem_bytes: None }],
        container: true,
    }
}

fn calibration() -> Calibration {
    Calibration { cpu_gflops: 42.5, download_mbps: Some(940.25), latency_ms: Some(0.75), measured_at: 1_766_300_000_000 }
}

fn node() -> Node {
    Node {
        id: "n_7f3a".into(),
        name: "agent-1".into(),
        labels: vec!["docker".into(), "cpu".into()],
        state: NodeState::Busy,
        hardware: hardware(),
        calibration: Some(calibration()),
        agent_version: "0.1.0".into(),
        enrolled_at: 1_766_300_000_000,
        last_seen: 1_766_300_060_000,
        system: Some(sample_system(1_766_300_060_000)),
        work: Some(NodeWork { run_id: "r_1".into(), round: 3, work_id: "w_9".into() }),
    }
}

fn node_bare() -> Node {
    Node {
        id: "n_2".into(),
        name: "laptop".into(),
        labels: vec![],
        state: NodeState::Online,
        hardware: Hardware { os: "macos".into(), arch: "aarch64".into(), hostname: "mbp".into(), cpus: 10, mem_total_bytes: 17_179_869_184, gpus: vec![], container: false },
        calibration: Some(Calibration { cpu_gflops: 120.0, download_mbps: None, latency_ms: None, measured_at: 1 }),
        agent_version: "0.1.0".into(),
        enrolled_at: 2,
        last_seen: 3,
        system: None,
        work: None,
    }
}

fn spec_sgns() -> ArchitectureSpec {
    ArchitectureSpec { schema: 1, name: "word2vec".into(), task: Task::EmbeddingSgns, layers: vec![Layer::Embedding { dim: 64 }] }
}

fn spec_all_layers() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 1,
        name: "encoder".into(),
        task: Task::EmbeddingContrastive,
        layers: vec![
            Layer::Embedding { dim: 128 },
            Layer::MeanPool,
            Layer::Linear { out: 64, bias: true },
            Layer::Activation { function: Activation::Relu },
            Layer::Activation { function: Activation::Gelu },
            Layer::Activation { function: Activation::Tanh },
            Layer::LayerNorm,
            Layer::Dropout { p: 0.25 },
            Layer::Linear { out: 32, bias: false },
            Layer::L2Normalize,
        ],
    }
}

fn spec_classifier() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 1,
        name: "bow".into(),
        task: Task::Classifier,
        layers: vec![Layer::Embedding { dim: 32 }, Layer::MeanPool, Layer::Linear { out: 0, bias: true }],
    }
}

fn recipe_contrastive_cosine() -> Recipe {
    Recipe {
        schedule: Schedule::Cosine,
        balance: Balance::BySpeed,
        sgns: None,
        contrastive: Some(ContrastiveParams { temperature: 0.05 }),
        outer: OuterOptimizer { lr: 1.0, momentum: 0.0, nesterov: false },
        ..defaults::recipe(Task::EmbeddingContrastive)
    }
}

fn recipe_constant() -> Recipe {
    Recipe { schedule: Schedule::Constant, weight_decay: 0.01, ..defaults::recipe(Task::Classifier) }
}

fn eval(round: u32) -> EvalReport {
    EvalReport { round, holdout_loss: 2.5, neighbor_accuracy: Some(0.625), accuracy: None }
}

fn eval_cls(round: u32) -> EvalReport {
    EvalReport { round, holdout_loss: 0.5, neighbor_accuracy: None, accuracy: Some(0.875) }
}

fn run() -> Run {
    Run {
        id: "r_1".into(),
        name: "w2v toy".into(),
        state: RunState::Running,
        created_at: 1_766_300_000_000,
        started_at: Some(1_766_300_001_000),
        finished_at: None,
        dataset_version: "v_0123456789abcdef".into(),
        architecture: spec_sgns(),
        architecture_id: Some("a_1".into()),
        recipe: defaults::recipe(Task::EmbeddingSgns),
        members: vec![
            Member { node_id: "n_7f3a".into(), joined_round: 0, left_round: None, pending: None },
            Member { node_id: "n_2".into(), joined_round: 2, left_round: None, pending: Some(Pending::Leave) },
            Member { node_id: "n_3".into(), joined_round: 4, left_round: None, pending: Some(Pending::Join) },
            Member { node_id: "n_4".into(), joined_round: 0, left_round: Some(3), pending: None },
        ],
        round: 5,
        parent: Some(ParentRef { run_id: "r_0".into(), round: 8 }),
        hypothesis: Some("Two nodes reach the same loss".into()),
        champion: Some(4),
        best: Some(eval(4)),
        last_eval: Some(eval(5)),
        vocab_size: Some(812),
        params: Some(103_936),
        error: None,
    }
}

fn run_states() -> Vec<Run> {
    let mut out = vec![run()];
    for (i, state) in [RunState::Queued, RunState::Paused, RunState::Completed, RunState::Failed, RunState::Stopped].into_iter().enumerate() {
        out.push(Run {
            id: format!("r_s{i}"),
            state,
            started_at: None,
            finished_at: if state == RunState::Queued { None } else { Some(1_766_300_900_000) },
            architecture: spec_classifier(),
            architecture_id: None,
            recipe: recipe_constant(),
            members: vec![],
            round: 0,
            parent: None,
            hypothesis: None,
            champion: None,
            best: None,
            last_eval: Some(eval_cls(0)),
            vocab_size: None,
            params: None,
            error: if state == RunState::Failed { Some("no data".into()) } else { None },
            ..run()
        });
    }
    out
}

fn round_record() -> RoundRecord {
    RoundRecord {
        round: 5,
        started_at: 1_766_300_100_000,
        ended_at: 1_766_300_112_500,
        members: vec![
            RoundMember { node_id: "n_7f3a".into(), outcome: MemberOutcome::Done, examples: 6400, steps: 50, batch: 128, final_loss: Some(2.25), duration_ms: 12_000, upload_bytes: 208_000, examples_per_sec: 533.5 },
            RoundMember { node_id: "n_2".into(), outcome: MemberOutcome::Failed, examples: 0, steps: 0, batch: 128, final_loss: None, duration_ms: 300, upload_bytes: 0, examples_per_sec: 0.0 },
            RoundMember { node_id: "n_3".into(), outcome: MemberOutcome::Timeout, examples: 1200, steps: 10, batch: 128, final_loss: Some(3.5), duration_ms: 120_000, upload_bytes: 0, examples_per_sec: 10.0 },
            RoundMember { node_id: "n_4".into(), outcome: MemberOutcome::Dropped, examples: 640, steps: 5, batch: 128, final_loss: Some(3.0), duration_ms: 5_000, upload_bytes: 0, examples_per_sec: 128.0 },
        ],
        train_loss: Some(2.25),
        eval: Some(eval(5)),
        outer_update_norm: 0.125,
        inner_lr: 0.01,
    }
}

fn round_record_bare() -> RoundRecord {
    RoundRecord { round: 0, started_at: 1, ended_at: 2, members: vec![], train_loss: None, eval: None, outer_update_norm: 0.0, inner_lr: 0.001 }
}

fn metric_points() -> Vec<MetricPoint> {
    vec![
        MetricPoint { seq: 101, run_id: "r_1".into(), node_id: Some("n_7f3a".into()), round: 5, step: 251, name: "train/loss".into(), value: 2.5, t: 1_766_300_101_000 },
        MetricPoint { seq: 102, run_id: "r_1".into(), node_id: None, round: 5, step: 300, name: "eval/holdout_loss".into(), value: 2.75, t: 1_766_300_112_500 },
    ]
}

fn version(id: &str, parent: Option<&str>, ops: Vec<DatasetOp>) -> DatasetVersion {
    DatasetVersion {
        id: id.into(),
        dataset_id: "d_1".into(),
        parent: parent.map(Into::into),
        label: if parent.is_some() { "v2".into() } else { "v1".into() },
        ops,
        stats: DatasetStats { records: 2000, train_records: 1800, holdout_records: 200, tokens: 18_000, distinct_words: 140, bytes: 96_000 },
        holdout_fraction: 0.1,
        has_categories: true,
        created_at: 1_766_300_000_000,
    }
}

fn all_ops() -> Vec<DatasetOp> {
    vec![
        DatasetOp::Subsample { fraction: 0.5, seed: 7 },
        DatasetOp::Shuffle { seed: 9 },
        DatasetOp::Filter { contains: Some("cat".into()), regex: None, exclude: false },
        DatasetOp::Filter { contains: None, regex: Some("^the .*".into()), exclude: true },
        DatasetOp::Dedup,
        DatasetOp::Lowercase,
        DatasetOp::Holdout { fraction: 0.2, seed: 3 },
        DatasetOp::WordDropout { p: 0.1, copies: 2, seed: 11 },
    ]
}

fn main() {
    let dir = std::env::args().nth(1).expect("output dir");
    let dir = Path::new(&dir);
    std::fs::create_dir_all(dir).unwrap();

    write(dir, "Status", &[Status { api_version: API_VERSION.into(), control_version: "0.1.0".into(), started_at: 1_766_300_000_000, server_urls: vec!["http://192.168.0.10:7700".into()], nodes_online: 2, runs_active: 1 }]);
    write(dir, "ApiError", &[ApiError { code: "not_found".into(), message: "no run r_9".into() }]);
    write(dir, "Node", &[node(), node_bare()]);
    let states: Vec<Node> = [NodeState::Online, NodeState::Busy, NodeState::Draining, NodeState::Offline, NodeState::Revoked]
        .into_iter()
        .map(|state| Node { state, ..node_bare() })
        .collect();
    write(dir, "NodeStates", &states);
    write(dir, "UpdateNode", &[UpdateNode { name: Some("gpu-box".into()), labels: Some(vec!["gpu".into()]), drain: Some(true) }, UpdateNode::default()]);
    write(dir, "SystemSample", &[sample_system(5), SystemSample { load1: None, ..sample_system(6) }]);
    write(dir, "CreateEnrollCode", &[CreateEnrollCode { labels: vec!["lab".into()], ttl_secs: Some(3600), max_uses: Some(3) }, CreateEnrollCode::default()]);
    let code = EnrollCode { code: "BCDF-GHJK".into(), labels: vec!["lab".into()], created_at: 1_766_300_000_000, expires_at: 1_766_300_600_000, max_uses: 1, uses: 0, used_by: vec![] };
    write(dir, "EnrollCode", &[code.clone(), EnrollCode { code: "BCDF-****".into(), uses: 1, used_by: vec!["n_7f3a".into()], ..code.clone() }]);
    write(dir, "EnrollCodeCreated", &[EnrollCodeCreated {
        enroll: code.clone(),
        server_urls: vec!["http://192.168.0.10:7700".into(), "http://10.0.0.5:7700".into()],
        join_command: "cav-studio-agent join --server http://192.168.0.10:7700 --code BCDF-GHJK".into(),
        docker_command: "docker run -d -e CAV_STUDIO_SERVER=http://192.168.0.10:7700 -e CAV_STUDIO_CODE=BCDF-GHJK cav-studio-agent".into(),
    }]);
    write(dir, "ArchitectureSpec", &[spec_sgns(), spec_all_layers(), spec_classifier()]);
    write(dir, "Architecture", &[Architecture { id: "a_1".into(), name: "word2vec 64".into(), spec: spec_sgns(), created_at: 1_766_300_000_000, source: "template:word2vec".into() }]);
    write(dir, "CreateArchitecture", &[
        CreateArchitecture { name: "enc".into(), spec: spec_all_layers(), source: Some("fork:a_1".into()) },
        CreateArchitecture { name: "bow".into(), spec: spec_classifier(), source: None },
    ]);
    write(dir, "Template", &[Template {
        id: "word2vec".into(),
        title: "Word embeddings (word2vec)".into(),
        description: "Skip-gram with negative sampling".into(),
        spec: spec_sgns(),
        dataset_kind: DatasetKind::Text,
        presets: defaults::presets(Task::EmbeddingSgns),
    }, Template {
        id: "sentence-encoder".into(),
        title: "Sentence encoder".into(),
        description: "In-batch InfoNCE".into(),
        spec: spec_all_layers(),
        dataset_kind: DatasetKind::Pairs,
        presets: defaults::presets(Task::EmbeddingContrastive),
    }, Template {
        id: "bow-classifier".into(),
        title: "Text classifier".into(),
        description: "Bag of words".into(),
        spec: spec_classifier(),
        dataset_kind: DatasetKind::Labeled,
        presets: defaults::presets(Task::Classifier),
    }]);
    write(dir, "AnalyzeRequest", &[
        AnalyzeRequest { spec: spec_classifier(), vocab_size: 5000, num_labels: Some(4), recipe: Some(recipe_constant()) },
        AnalyzeRequest { spec: spec_sgns(), vocab_size: 5000, num_labels: None, recipe: None },
    ]);
    write(dir, "Analysis", &[
        Analysis {
            valid: true,
            errors: vec![],
            params: 640_000,
            layers: vec![LayerAnalysis { index: 0, kind: "embedding".into(), params: 640_000, output_shape: "[seq, 64]".into() }],
            flops_per_example: 3_840_000,
            train_memory_bytes: 10_240_000,
            warnings: vec!["dim 2048 for a vocabulary of 500".into()],
        },
        Analysis { valid: false, errors: vec!["the first layer must be embedding".into()], params: 0, layers: vec![], flops_per_example: 0, train_memory_bytes: 0, warnings: vec![] },
    ]);
    write(dir, "DatasetSource", &[
        DatasetSource::Text { text: "the cat sat\nthe dog ran".into() },
        DatasetSource::Jsonl { jsonl: "{\"a\":\"x\",\"b\":\"y\"}".into() },
        DatasetSource::Synthetic { generator: "semantic_toy".into(), records: 2000, seed: 42 },
    ]);
    write(dir, "DatasetOp", &all_ops());
    write(dir, "Dataset", &[Dataset {
        id: "d_1".into(),
        name: "toy".into(),
        kind: DatasetKind::Text,
        created_at: 1_766_300_000_000,
        versions: vec![version("v_0123456789abcdef", None, vec![]), version("v_fedcba9876543210", Some("v_0123456789abcdef"), all_ops())],
    }]);
    write(dir, "CreateDataset", &[
        CreateDataset { name: "toy".into(), kind: DatasetKind::Text, source: DatasetSource::Synthetic { generator: "semantic_toy".into(), records: 2000, seed: 42 } },
        CreateDataset { name: "pairs".into(), kind: DatasetKind::Pairs, source: DatasetSource::Jsonl { jsonl: "{\"a\":\"x\",\"b\":\"y\"}".into() } },
        CreateDataset { name: "labels".into(), kind: DatasetKind::Labeled, source: DatasetSource::Text { text: "x".into() } },
    ]);
    write(dir, "CreateVersion", &[CreateVersion { from: "v_0123456789abcdef".into(), ops: all_ops(), label: Some("noisy".into()) }, CreateVersion { from: "v_0123456789abcdef".into(), ops: vec![], label: None }]);
    write(dir, "DatasetPreview", &[DatasetPreview {
        version: "v_0123456789abcdef".into(),
        records: vec![
            PreviewRecord { record: serde_json::json!({"text": "the cat sat on the mat"}), holdout: false },
            PreviewRecord { record: serde_json::json!({"a": "red apple", "b": "green pear"}), holdout: true },
            PreviewRecord { record: serde_json::json!({"text": "I feel happy", "label": "emotions"}), holdout: false },
        ],
        categories: BTreeMap::from([("cat".to_string(), "animals".to_string()), ("red".to_string(), "colors".to_string())]),
    }]);
    write(dir, "Recipe", &[defaults::recipe(Task::EmbeddingSgns), recipe_contrastive_cosine(), recipe_constant()]);
    write(dir, "Presets", &[defaults::presets(Task::EmbeddingSgns), defaults::presets(Task::EmbeddingContrastive), defaults::presets(Task::Classifier)]);
    write(dir, "CreateRun", &[
        CreateRun {
            name: "w2v".into(),
            dataset_version: "v_0123456789abcdef".into(),
            architecture: ArchitectureRef::Template { id: "word2vec".into() },
            recipe: defaults::recipe(Task::EmbeddingSgns),
            nodes: NodeSelection { ids: vec![], auto: true, max: Some(4) },
            parent: None,
            hypothesis: Some("baseline".into()),
        },
        CreateRun {
            name: "fork".into(),
            dataset_version: "v_fedcba9876543210".into(),
            architecture: ArchitectureRef::Inline { spec: spec_sgns() },
            recipe: recipe_constant(),
            nodes: NodeSelection { ids: vec!["n_7f3a".into(), "n_2".into()], auto: false, max: None },
            parent: Some(ParentRef { run_id: "r_1".into(), round: 4 }),
            hypothesis: None,
        },
        CreateRun {
            name: "saved".into(),
            dataset_version: "v_0123456789abcdef".into(),
            architecture: ArchitectureRef::Saved { id: "a_1".into() },
            recipe: recipe_contrastive_cosine(),
            nodes: NodeSelection::default(),
            parent: None,
            hypothesis: None,
        },
    ]);
    write(dir, "Run", &run_states());
    write(dir, "MembershipChange", &[MembershipChange { add: vec!["n_3".into()], remove: vec!["n_2".into()] }, MembershipChange::default()]);
    write(dir, "RoundRecord", &[round_record(), round_record_bare()]);
    write(dir, "MetricsPage", &[MetricsPage { points: metric_points(), next_seq: 103 }]);
    write(dir, "Checkpoint", &[Checkpoint { round: 4, created_at: 1_766_300_100_000, bytes: 415_744, eval: Some(eval(4)) }, Checkpoint { round: 5, created_at: 1_766_300_112_500, bytes: 415_744, eval: None }]);
    write(dir, "Promote", &[Promote { round: Some(4) }, Promote { round: None }]);
    write(dir, "InferRequest", &[
        InferRequest { round: Some(4), op: InferOp::Neighbors { query: "cat".into(), k: 8 } },
        InferRequest { round: None, op: InferOp::Similarity { a: "cat".into(), b: "dog".into() } },
        InferRequest { round: None, op: InferOp::Project { words: Some(vec!["cat".into(), "red".into()]), limit: 200 } },
        InferRequest { round: Some(2), op: InferOp::Project { words: None, limit: 150 } },
        InferRequest { round: None, op: InferOp::Classify { text: "I feel great".into() } },
    ]);
    write(dir, "InferResponse", &[
        InferResponse::Neighbors { round: 4, items: vec![Scored { item: "dog".into(), score: 0.875 }, Scored { item: "horse".into(), score: 0.75 }] },
        InferResponse::Similarity { round: 4, score: 0.5 },
        InferResponse::Project { round: 4, points: vec![Point2 { item: "cat".into(), x: 0.5, y: -1.25, category: Some("animals".into()) }, Point2 { item: "the".into(), x: 0.0, y: 0.0, category: None }] },
        InferResponse::Classify { round: 4, labels: vec![Scored { item: "emotions".into(), score: 0.75 }, Scored { item: "colors".into(), score: 0.25 }] },
    ]);
    write(dir, "Event", &[
        Event::NodeUpdated { node: node() },
        Event::NodeRemoved { node_id: "n_2".into() },
        Event::RunUpdated { run: run() },
        Event::RoundCompleted { run_id: "r_1".into(), round: round_record() },
        Event::Metrics { points: metric_points() },
        Event::EnrollCodeUsed { code: "BCDF-****".into(), node_id: "n_7f3a".into() },
    ]);
    // Agent protocol: not used by the app, kept for completeness of the mirror.
    write(dir, "EnrollRequest", &[EnrollRequest { code: "BCDF-GHJK".into(), name: "agent-1".into(), hardware: hardware(), calibration: Some(calibration()), agent_version: "0.1.0".into(), labels: vec!["gpu".into(), "lab".into()] }, EnrollRequest { code: "BCDF-GHJK".into(), name: "agent-2".into(), hardware: hardware(), calibration: None, agent_version: "0.1.0".into(), labels: vec![] }]);
    write(dir, "EnrollResponse", &[EnrollResponse { node_id: "n_7f3a".into(), token: "tok".into(), heartbeat_secs: 5 }]);
    write(dir, "Heartbeat", &[
        Heartbeat { state: AgentState::Idle, system: sample_system(1), work_id: None },
        Heartbeat { state: AgentState::Working, system: sample_system(2), work_id: Some("w_9".into()) },
    ]);
    write(dir, "HeartbeatResponse", &[HeartbeatResponse { commands: vec![AgentCommand::Drain, AgentCommand::Undrain, AgentCommand::Abort { work_id: "w_9".into() }, AgentCommand::Recalibrate, AgentCommand::Revoked] }]);
    write(dir, "WorkUnit", &[WorkUnit {
        id: "w_9".into(),
        run_id: "r_1".into(),
        round: 5,
        lease_secs: 30,
        architecture: spec_sgns(),
        recipe: defaults::recipe(Task::EmbeddingSgns),
        dataset_version: "v_0123456789abcdef".into(),
        vocab_id: "abc".into(),
        shard: Shard { index: 0, count: 2 },
        steps: 50,
        batch: 128,
        lr: 0.01,
        seed: 1234,
        global_step_base: 250,
        num_labels: None,
    }]);
    write(dir, "WorkMetrics", &[WorkMetrics { points: vec![StepPoint { step: 1, loss: 4.5, lr: 0.01, examples_per_sec: 512.5, t: 1 }], system: Some(sample_system(1)) }, WorkMetrics { points: vec![], system: None }]);
    write(dir, "WorkLeaseResponse", &[WorkLeaseResponse { keep_going: true }]);
    write(dir, "WorkResultMeta", &[WorkResultMeta { examples: 6400, steps: 50, final_loss: 2.25, duration_ms: 12_000 }]);
    write(dir, "WorkFailure", &[WorkFailure { error: "out of memory".into() }]);
    println!("fixtures written to {}", dir.display());
}
