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
    Calibration { cpu_gflops: 42.5, accelerator_tflops: Some(12.75), download_mbps: Some(940.25), latency_ms: Some(0.75), measured_at: 1_766_300_000_000 }
}

fn engines() -> Vec<EngineInfo> {
    vec![
        EngineInfo { kind: EngineKind::Native, version: "candle 0.11.1".into(), devices: vec![Device { kind: DeviceKind::Cpu, id: "cpu".into(), name: "8 cores".into(), mem_bytes: None, tflops: None }] },
        EngineInfo {
            kind: EngineKind::Pytorch,
            version: "torch 2.15.0+cu128".into(),
            devices: vec![
                Device { kind: DeviceKind::Cuda, id: "cuda:0".into(), name: "RTX 3060".into(), mem_bytes: Some(12_884_901_888), tflops: Some(12.75) },
                Device { kind: DeviceKind::Rocm, id: "cuda:1".into(), name: "RX 7600".into(), mem_bytes: Some(8_589_934_592), tflops: Some(21.5) },
                Device { kind: DeviceKind::Mps, id: "mps".into(), name: "Apple M3".into(), mem_bytes: None, tflops: Some(3.5) },
                Device { kind: DeviceKind::Xpu, id: "xpu:0".into(), name: "Arc A770".into(), mem_bytes: Some(17_179_869_184), tflops: None },
            ],
        },
    ]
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
        engines: engines(),
    }
}

fn node_bare() -> Node {
    Node {
        id: "n_2".into(),
        name: "laptop".into(),
        labels: vec![],
        state: NodeState::Online,
        hardware: Hardware { os: "macos".into(), arch: "aarch64".into(), hostname: "mbp".into(), cpus: 10, mem_total_bytes: 17_179_869_184, gpus: vec![], container: false },
        calibration: Some(Calibration { cpu_gflops: 120.0, accelerator_tflops: None, download_mbps: None, latency_ms: None, measured_at: 1 }),
        agent_version: "0.1.0".into(),
        enrolled_at: 2,
        last_seen: 3,
        system: None,
        work: None,
        engines: vec![],
    }
}

fn emb(dim: u32) -> Layer {
    Layer::Embedding { dim, scale_by_sqrt_dim: false }
}

fn spec_sgns() -> ArchitectureSpec {
    ArchitectureSpec { schema: 1, name: "word2vec".into(), task: Task::EmbeddingSgns, input: None, layers: vec![emb(64)] }
}

fn spec_all_layers() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 1,
        name: "encoder".into(),
        task: Task::EmbeddingContrastive,
        input: None,
        layers: vec![
            emb(128),
            Layer::MeanPool,
            Layer::Linear { out: 64, bias: true },
            Layer::Activation { function: Activation::Relu },
            Layer::Activation { function: Activation::Gelu },
            Layer::Activation { function: Activation::Tanh },
            Layer::Activation { function: Activation::Silu },
            Layer::Activation { function: Activation::Sigmoid },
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
        input: None,
        layers: vec![emb(32), Layer::ClsPool, Layer::Linear { out: 0, bias: true }],
    }
}

fn rms() -> Layer {
    Layer::Norm { kind: NormKind::Rms, eps: 1e-5 }
}

/// A Llama-style decoder: nested `Repeat` of two pre-norm `Residual` blocks.
fn spec_llama() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "llama-tiny".into(),
        task: Task::CausalLm,
        input: Some(InputSpec::Tokens { max_len: 256 }),
        layers: vec![
            emb(256),
            Layer::Repeat {
                count: 4,
                layers: vec![
                    Layer::Residual {
                        layers: vec![
                            rms(),
                            Layer::Attention { heads: 8, kv_heads: 2, head_dim: None, causal: true, rope: Some(Rope { theta: 10000.0 }), qk_norm: false, bias: false, window: None, window_ahead: None },
                        ],
                    },
                    Layer::Residual { layers: vec![rms(), Layer::Mlp { hidden: 688, activation: MlpActivation::Swiglu, bias: false }] },
                ],
            },
            rms(),
            Layer::LmHead { tie_embeddings: true },
        ],
    }
}

/// Every other language-model block, with every option set.
fn spec_lm_blocks() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "hybrid".into(),
        task: Task::CausalLm,
        input: Some(InputSpec::Tokens { max_len: 128 }),
        layers: vec![
            Layer::Embedding { dim: 64, scale_by_sqrt_dim: true },
            Layer::PositionalEmbedding { max_len: 128 },
            Layer::Norm { kind: NormKind::Layer, eps: 1e-6 },
            Layer::Attention { heads: 4, kv_heads: 4, head_dim: Some(16), causal: false, rope: None, qk_norm: true, bias: true, window: Some(64), window_ahead: Some(64) },
            Layer::Mlp { hidden: 256, activation: MlpActivation::Gelu, bias: true },
            Layer::Mlp { hidden: 256, activation: MlpActivation::Relu, bias: false },
            Layer::Mlp { hidden: 256, activation: MlpActivation::Silu, bias: false },
            Layer::Mlp { hidden: 256, activation: MlpActivation::Geglu, bias: false },
            Layer::Mlp { hidden: 256, activation: MlpActivation::GegluExact, bias: false },
            Layer::Moe { experts: 8, top_k: 2, hidden: 128, activation: MlpActivation::Swiglu, shared_experts: 1 },
            Layer::Recurrent { cell: RnnCell::Lstm, hidden: 64 },
            Layer::Recurrent { cell: RnnCell::Gru, hidden: 64 },
            Layer::Ssm { state: 16, conv: 4, expand: 2 },
            Layer::LmHead { tie_embeddings: false },
        ],
    }
}

fn spec_vision() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "lenet".into(),
        task: Task::ImageClassifier,
        input: Some(InputSpec::Image { channels: 1, height: 28, width: 28 }),
        layers: vec![
            Layer::Conv2d { out: 6, kernel: 5, stride: 1, padding: Some(2), bias: true },
            Layer::Norm2d { kind: Norm2dKind::Batch, groups: None },
            Layer::Pool2d { kind: PoolKind::Max, kernel: 2, stride: None },
            Layer::Conv2d { out: 16, kernel: 5, stride: 2, padding: None, bias: false },
            Layer::Norm2d { kind: Norm2dKind::Group, groups: Some(4) },
            Layer::Pool2d { kind: PoolKind::Avg, kernel: 2, stride: Some(2) },
            Layer::GlobalPool,
            Layer::Flatten,
            Layer::Linear { out: 10, bias: true },
        ],
    }
}

fn spec_diffusion() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "ddpm".into(),
        task: Task::ImageDiffusion,
        input: Some(InputSpec::Image { channels: 3, height: 32, width: 32 }),
        layers: vec![
            Layer::PatchEmbed { patch: 4, dim: 64 },
            Layer::Upsample { factor: 2 },
            Layer::UNet { channels: 64, levels: 3, blocks_per_level: 2, attention_levels: vec![1, 2] },
        ],
    }
}

fn spec_audio() -> ArchitectureSpec {
    ArchitectureSpec {
        schema: 2,
        name: "ctc".into(),
        task: Task::SpeechToText,
        input: Some(InputSpec::Audio { mels: 80, frames: 3000 }),
        layers: vec![
            Layer::Conv1d { out: 64, kernel: 3, stride: 2, padding: Some(1), bias: true },
            Layer::Conv1d { out: 64, kernel: 3, stride: 1, padding: None, bias: false },
            Layer::Linear { out: 32, bias: true },
        ],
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

/// Every figure the best round can be chosen by, and a ranker's label.
fn recipes_selection() -> Vec<Recipe> {
    [BestBy::Loss, BestBy::Accuracy, BestBy::F1, BestBy::TopK]
        .map(|best_by| Recipe {
            selection: Selection { best_by, positive: (best_by == BestBy::TopK).then(|| "yes".into()), top_k: 8 },
            ..defaults::recipe(Task::Classifier)
        })
        .into()
}

fn recipe_constant() -> Recipe {
    Recipe { schedule: Schedule::Constant, weight_decay: 0.01, ..defaults::recipe(Task::Classifier) }
}

/// Every tokenizer, engine and precision value, and the language-model params.
fn recipe_lm() -> Recipe {
    defaults::presets(Task::CausalLm).remove("balanced").unwrap()
}

fn recipe_lm_pytorch() -> Recipe {
    Recipe { engine: EngineChoice::Pytorch, precision: Precision::Bf16, grad_clip: 0.5, lm: Some(LmParams { seq_len: 512 }), ..recipe_lm() }
}

fn recipe_char_native() -> Recipe {
    Recipe {
        engine: EngineChoice::Native,
        precision: Precision::Fp16,
        grad_clip: 0.0,
        tokenizer: TokenizerSpec { kind: TokenizerKind::Char, vocab_size: 4096 },
        ..recipe_lm()
    }
}

/// Every weighting and combine rule, a bound on the weights, a quorum and a distance check.
fn recipes_aggregation() -> Vec<Recipe> {
    let base = defaults::recipe(Task::EmbeddingSgns);
    vec![
        Recipe {
            aggregation: Aggregation { weighting: Weighting::Uniform, max_weight: Some(0.5), rule: CombineRule::TrimmedMean { trim: 1 }, quorum: 3, max_distance_ratio: 2.5 },
            ..base.clone()
        },
        Recipe { aggregation: Aggregation { rule: CombineRule::Median, quorum: 2, ..Aggregation::default() }, ..base }
    ]
}

fn eval(round: u32) -> EvalReport {
    EvalReport { round, holdout_loss: 2.5, neighbor_accuracy: Some(0.625), accuracy: None, f1: None, top_k: None, perplexity: None }
}

fn eval_cls(round: u32) -> EvalReport {
    EvalReport { round, holdout_loss: 0.5, neighbor_accuracy: None, accuracy: Some(0.875), f1: Some(0.75), top_k: Some(0.625), perplexity: None }
}

fn eval_lm(round: u32) -> EvalReport {
    EvalReport { round, holdout_loss: 3.25, neighbor_accuracy: None, accuracy: None, f1: None, top_k: None, perplexity: Some(25.79) }
}

fn recipe_pretrained() -> Recipe {
    Recipe { inner_lr: 3e-5, tokenizer: TokenizerSpec { kind: TokenizerKind::Pretrained, vocab_size: 4096 }, ..defaults::recipe(Task::Classifier) }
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
        parent: Some(ParentRef { run_id: "r_0".into(), round: 8, reset_head: false }),
        hypothesis: Some("Two nodes reach the same loss".into()),
        champion: Some(4),
        best: Some(eval(4)),
        last_eval: Some(eval(5)),
        vocab_size: Some(812),
        params: Some(103_936),
        error: None,
        base: None,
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
            base: if state == RunState::Completed { Some(BaseRef { id: "ba_1".into(), name: "mmBERT".into() }) } else { None },
            error: if state == RunState::Failed { Some("no data".into()) } else { None },
            ..run()
        });
    }
    out.push(Run {
        id: "r_lm".into(),
        name: "llama tiny".into(),
        architecture: spec_llama(),
        architecture_id: None,
        recipe: recipe_lm_pytorch(),
        best: Some(eval_lm(4)),
        last_eval: Some(eval_lm(5)),
        vocab_size: Some(4096),
        params: Some(3_412_224),
        ..run()
    });
    out
}

fn round_record() -> RoundRecord {
    RoundRecord {
        round: 5,
        started_at: 1_766_300_100_000,
        ended_at: 1_766_300_112_500,
        members: vec![
            RoundMember { node_id: "n_7f3a".into(), outcome: MemberOutcome::Done, examples: 6400, steps: 50, batch: 128, final_loss: Some(2.25), duration_ms: 12_000, upload_bytes: 208_000, examples_per_sec: 533.5, engine: EngineKind::Pytorch, device: Some("cuda:0".into()), tokens_per_sec: Some(136_576.0), weight: Some(0.75), drift: Some(0.0625), rejected: None, train_ms: Some(9_600) },
            RoundMember { node_id: "n_2".into(), outcome: MemberOutcome::Failed, examples: 0, steps: 0, batch: 128, final_loss: None, duration_ms: 300, upload_bytes: 0, examples_per_sec: 0.0, engine: EngineKind::Native, device: None, tokens_per_sec: None , weight: None, drift: None, rejected: None, train_ms: None },
            RoundMember { node_id: "n_3".into(), outcome: MemberOutcome::Timeout, examples: 1200, steps: 10, batch: 128, final_loss: Some(3.5), duration_ms: 120_000, upload_bytes: 0, examples_per_sec: 10.0, engine: EngineKind::Native, device: None, tokens_per_sec: None , weight: None, drift: None, rejected: None, train_ms: None },
            RoundMember { node_id: "n_4".into(), outcome: MemberOutcome::Dropped, examples: 640, steps: 5, batch: 128, final_loss: Some(3.0), duration_ms: 5_000, upload_bytes: 0, examples_per_sec: 128.0, engine: EngineKind::Native, device: None, tokens_per_sec: None , weight: None, drift: None, rejected: None, train_ms: None },
            RoundMember { node_id: "n_5".into(), outcome: MemberOutcome::Done, examples: 3200, steps: 50, batch: 64, final_loss: Some(9.5), duration_ms: 11_000, upload_bytes: 208_000, examples_per_sec: 290.75, engine: EngineKind::Native, device: Some("cpu".into()), tokens_per_sec: None, weight: Some(0.0), drift: Some(4.5), rejected: Some(Rejection::TooFar), train_ms: None },
            RoundMember { node_id: "n_6".into(), outcome: MemberOutcome::Done, examples: 3200, steps: 50, batch: 64, final_loss: None, duration_ms: 11_500, upload_bytes: 208_000, examples_per_sec: 278.25, engine: EngineKind::Native, device: Some("cpu".into()), tokens_per_sec: None, weight: Some(0.0), drift: None, rejected: Some(Rejection::NotFinite), train_ms: None },
            RoundMember { node_id: "n_8".into(), outcome: MemberOutcome::Done, examples: 3200, steps: 50, batch: 64, final_loss: Some(2.5), duration_ms: 10_500, upload_bytes: 1_024, examples_per_sec: 304.75, engine: EngineKind::Native, device: Some("cpu".into()), tokens_per_sec: None, weight: Some(0.0), drift: None, rejected: Some(Rejection::Shape), train_ms: None },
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

fn round_record_lm() -> RoundRecord {
    RoundRecord { round: 3, eval: Some(eval_lm(3)), ..round_record() }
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

fn tpl_design(id: &str) -> Template {
    Template {
        id: id.into(),
        title: format!("{id} (design)"),
        description: "Design and analysis only".into(),
        family: TemplateFamily::Vision,
        tags: vec!["design".into()],
        params: 61_706,
        reference_vocab: 0,
        trainable_with: vec![],
        spec: spec_vision(),
        dataset_kind: None,
        presets: BTreeMap::new(),
    }
}

fn activity() -> Vec<ActivityItem> {
    vec![
        ActivityItem {
            seq: 77,
            t: 1_766_300_112_500,
            kind: "round_completed".into(),
            run_id: Some("r_1".into()),
            node_id: None,
            run_name: Some("w2v toy".into()),
            node_name: None,
            data: serde_json::json!({"round": 5, "duration_ms": 12500, "holdout_loss": 2.5}),
        },
        ActivityItem {
            seq: 78,
            t: 1_766_300_130_000,
            kind: "round_short".into(),
            run_id: Some("r_1".into()),
            node_id: None,
            run_name: Some("w2v toy".into()),
            node_name: None,
            data: serde_json::json!({"round": 6, "usable": 2, "quorum": 3, "attempt": 1, "retrying": true, "reason": "round 6: 2 usable results, the recipe's quorum is 3"}),
        },
        ActivityItem {
            seq: 76,
            t: 1_766_300_100_000,
            kind: "node_state".into(),
            run_id: None,
            node_id: Some("n_2".into()),
            run_name: None,
            node_name: Some("laptop".into()),
            data: serde_json::json!({"state": "offline"}),
        },
    ]
}

fn work_unit_base() -> WorkUnit {
    WorkUnit {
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
        engine: EngineKind::Native,
        device: None,
    }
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
    write(dir, "ArchitectureSpec", &[spec_sgns(), spec_all_layers(), spec_classifier(), spec_llama(), spec_lm_blocks(), spec_vision(), spec_diffusion(), spec_audio()]);
    write(dir, "InputSpec", &[InputSpec::Tokens { max_len: 256 }, InputSpec::Image { channels: 3, height: 32, width: 32 }, InputSpec::Audio { mels: 80, frames: 3000 }]);
    write(dir, "Architecture", &[
        Architecture { id: "a_1".into(), name: "word2vec 64".into(), spec: spec_sgns(), created_at: 1_766_300_000_000, source: "template:word2vec".into(), params: Some(320_000) },
        Architecture { id: "a_2".into(), name: "llama".into(), spec: spec_llama(), created_at: 1_766_300_000_000, source: "user".into(), params: None },
    ]);
    write(dir, "CreateArchitecture", &[
        CreateArchitecture { name: "enc".into(), spec: spec_all_layers(), source: Some("fork:a_1".into()) },
        CreateArchitecture { name: "bow".into(), spec: spec_classifier(), source: None },
    ]);
    write(dir, "Template", &[
        Template {
            id: "word2vec".into(),
            title: "Word embeddings (word2vec)".into(),
            description: "Skip-gram with negative sampling".into(),
            family: TemplateFamily::Embedding,
            tags: vec!["sgns".into()],
            params: 640_000,
            reference_vocab: 5000,
            trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
            spec: spec_sgns(),
            dataset_kind: Some(DatasetKind::Text),
            presets: defaults::presets(Task::EmbeddingSgns),
        },
        Template {
            id: "sentence-encoder".into(),
            title: "Sentence encoder".into(),
            description: "In-batch InfoNCE".into(),
            family: TemplateFamily::Encoder,
            tags: vec![],
            params: 660_000,
            reference_vocab: 5000,
            trainable_with: vec![EngineKind::Native],
            spec: spec_all_layers(),
            dataset_kind: Some(DatasetKind::Pairs),
            presets: defaults::presets(Task::EmbeddingContrastive),
        },
        Template {
            id: "bow-classifier".into(),
            title: "Text classifier".into(),
            description: "Bag of words".into(),
            family: TemplateFamily::Classifier,
            tags: vec!["bow".into()],
            params: 160_000,
            reference_vocab: 5000,
            trainable_with: vec![EngineKind::Native],
            spec: spec_classifier(),
            dataset_kind: Some(DatasetKind::Labeled),
            presets: defaults::presets(Task::Classifier),
        },
        Template {
            id: "llama-tiny".into(),
            title: "Llama (tiny)".into(),
            description: "Pre-norm decoder with RoPE, GQA and SwiGLU".into(),
            family: TemplateFamily::Llm,
            tags: vec!["rope".into(), "gqa".into(), "swiglu".into(), "tied".into(), "≈3M".into()],
            params: 3_412_224,
            reference_vocab: 4096,
            trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
            spec: spec_llama(),
            dataset_kind: Some(DatasetKind::Text),
            presets: defaults::presets(Task::CausalLm),
        },
        Template { id: "mixtral-tiny".into(), family: TemplateFamily::Moe, spec: spec_lm_blocks(), trainable_with: vec![EngineKind::Pytorch], ..tpl_design("mixtral-tiny") },
        Template { id: "mamba-tiny".into(), family: TemplateFamily::Ssm, ..tpl_design("mamba-tiny") },
        Template { id: "lenet5".into(), family: TemplateFamily::Vision, spec: spec_vision(), ..tpl_design("lenet5") },
        Template { id: "audio-cnn".into(), family: TemplateFamily::Audio, spec: spec_audio(), ..tpl_design("audio-cnn") },
        Template { id: "ddpm-unet".into(), family: TemplateFamily::Diffusion, spec: spec_diffusion(), ..tpl_design("ddpm-unet") },
    ]);
    write(dir, "CreateBase", &[CreateBase { name: "mmBERT".into(), source: BaseSource::Path { path: "/models/mmbert".into() } }]);
    write(dir, "PretrainedBase", &[PretrainedBase {
        id: "ba_1".into(),
        name: "mmBERT".into(),
        created_at: 1_766_300_000_000,
        source: BaseSource::Path { path: "/models/mmbert".into() },
        model_type: "modernbert".into(),
        specs: vec![spec_classifier()],
        vocab_size: 256_000,
        params: 140_659_970,
        max_len: 8_192,
        bytes: 562_662_880,
        labels: vec!["drop".into(), "keep".into()],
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
            active_params: 640_000,
            layers: vec![LayerAnalysis { index: 0, path: "0".into(), depth: 0, kind: "embedding".into(), params: 640_000, output_shape: "[seq, 64]".into() }],
            flops_per_example: 3_840_000,
            train_memory_bytes: 10_240_000,
            kv_cache_bytes_per_token: None,
            suggested_tokens: None,
            trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
            warnings: vec!["dim 2048 for a vocabulary of 500".into()],
        },
        Analysis {
            valid: true,
            errors: vec![],
            params: 3_412_224,
            active_params: 3_412_224,
            layers: vec![
                LayerAnalysis { index: 0, path: "0".into(), depth: 0, kind: "embedding".into(), params: 1_048_576, output_shape: "[seq, 256]".into() },
                LayerAnalysis { index: 1, path: "1".into(), depth: 0, kind: "repeat".into(), params: 2_363_392, output_shape: "[seq, 256]".into() },
                LayerAnalysis { index: 2, path: "1.r0.0".into(), depth: 1, kind: "residual".into(), params: 164_096, output_shape: "[seq, 256]".into() },
                LayerAnalysis { index: 3, path: "1.r0.0.0".into(), depth: 2, kind: "norm".into(), params: 256, output_shape: "[seq, 256]".into() },
            ],
            flops_per_example: 20_473_344,
            train_memory_bytes: 54_595_584,
            kv_cache_bytes_per_token: Some(4096),
            suggested_tokens: Some(68_244_480),
            trainable_with: vec![EngineKind::Native, EngineKind::Pytorch],
            warnings: vec![],
        },
        Analysis {
            valid: false,
            errors: vec!["the first layer must be embedding".into()],
            params: 0,
            active_params: 0,
            layers: vec![],
            flops_per_example: 0,
            train_memory_bytes: 0,
            kv_cache_bytes_per_token: None,
            suggested_tokens: None,
            trainable_with: vec![],
            warnings: vec![],
        },
    ]);
    write(dir, "DatasetSource", &[
        DatasetSource::Text { text: "the cat sat\nthe dog ran".into(), split: TextSplit::Lines },
        DatasetSource::Files {
            files: vec![SourceFile { name: "a.txt".into(), text: "Once upon a time.\n\nThe end.".into() }, SourceFile { name: "b.md".into(), text: "# Title".into() }],
            split: TextSplit::Paragraphs,
        },
        DatasetSource::Path { path: "/data/books".into(), split: TextSplit::Document },
        DatasetSource::Jsonl { jsonl: "{\"a\":\"x\",\"b\":\"y\"}".into() },
        DatasetSource::Synthetic { generator: "semantic_toy".into(), records: 2000, seed: 42 },
    ]);
    write(dir, "DatasetOp", &all_ops());
    write(dir, "Dataset", &[
        Dataset {
            id: "d_1".into(),
            name: "toy".into(),
            kind: DatasetKind::Text,
            created_at: 1_766_300_000_000,
            version_count: 2,
            latest: Some(version("v_fedcba9876543210", Some("v_0123456789abcdef"), all_ops())),
            first: Some(version("v_0123456789abcdef", None, vec![])),
        },
        Dataset { id: "d_2".into(), name: "empty".into(), kind: DatasetKind::Pairs, created_at: 1_766_300_000_000, version_count: 0, latest: None, first: None },
    ]);
    write(dir, "DatasetVersion", &[version("v_0123456789abcdef", None, vec![]), version("v_fedcba9876543210", Some("v_0123456789abcdef"), all_ops())]);
    write(dir, "CreateDataset", &[
        CreateDataset { name: "toy".into(), kind: DatasetKind::Text, source: DatasetSource::Synthetic { generator: "semantic_toy".into(), records: 2000, seed: 42 } },
        CreateDataset { name: "pairs".into(), kind: DatasetKind::Pairs, source: DatasetSource::Jsonl { jsonl: "{\"a\":\"x\",\"b\":\"y\"}".into() } },
        CreateDataset { name: "labels".into(), kind: DatasetKind::Labeled, source: DatasetSource::Text { text: "x".into(), split: TextSplit::Lines } },
    ]);
    write(dir, "CreateVersion", &[CreateVersion { from: "v_0123456789abcdef".into(), ops: all_ops(), label: Some("noisy".into()) }, CreateVersion { from: "v_0123456789abcdef".into(), ops: vec![], label: None }]);
    write(dir, "DatasetPreview", &[DatasetPreview {
        version: "v_0123456789abcdef".into(),
        records: vec![
            PreviewRecord { index: 0, record: serde_json::json!({"text": "the cat sat on the mat"}), holdout: false },
            PreviewRecord { index: 1, record: serde_json::json!({"a": "red apple", "b": "green pear"}), holdout: true },
            PreviewRecord { index: 7, record: serde_json::json!({"text": "I feel happy", "label": "emotions"}), holdout: false },
        ],
        next_cursor: Some("c_20".into()),
        total: Some(2000),
        categories: BTreeMap::from([("cat".to_string(), "animals".to_string()), ("red".to_string(), "colors".to_string())]),
    }]);
    let mut recipes = vec![defaults::recipe(Task::EmbeddingSgns), recipe_contrastive_cosine(), recipe_constant(), recipe_lm(), recipe_lm_pytorch(), recipe_char_native(), recipe_pretrained()];
    recipes.extend(recipes_aggregation());
    recipes.extend(recipes_selection());
    write(dir, "Recipe", &recipes);
    write(dir, "Presets", &[
        defaults::presets(Task::EmbeddingSgns),
        defaults::presets(Task::EmbeddingContrastive),
        defaults::presets(Task::Classifier),
        defaults::presets(Task::CausalLm),
        defaults::presets(Task::ImageClassifier),
        defaults::presets(Task::ImageDiffusion),
        defaults::presets(Task::SpeechToText),
    ]);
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
            parent: Some(ParentRef { run_id: "r_1".into(), round: 4, reset_head: false }),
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
        CreateRun {
            name: "pretrained".into(),
            dataset_version: "v_0123456789abcdef".into(),
            architecture: ArchitectureRef::Pretrained { id: "ba_1".into(), task: Some(Task::Classifier), max_len: Some(512) },
            recipe: recipe_pretrained(),
            nodes: NodeSelection::default(),
            parent: None,
            hypothesis: None,
        },
        CreateRun {
            name: "another task".into(),
            dataset_version: "v_0123456789abcdef".into(),
            architecture: ArchitectureRef::Parent { task: Some(Task::Classifier) },
            recipe: recipe_pretrained(),
            nodes: NodeSelection::default(),
            parent: Some(ParentRef { run_id: "r_1".into(), round: 4, reset_head: true }),
            hypothesis: None,
        },
    ]);
    write(dir, "Run", &run_states());
    write(dir, "MembershipChange", &[MembershipChange { add: vec!["n_3".into()], remove: vec!["n_2".into()] }, MembershipChange::default()]);
    write(dir, "RoundRecord", &[round_record(), round_record_bare(), round_record_lm()]);
    write(dir, "MetricsPage", &[MetricsPage { points: metric_points(), next_seq: 103 }]);
    write(dir, "Checkpoint", &[Checkpoint { round: 4, created_at: 1_766_300_100_000, bytes: 415_744, eval: Some(eval(4)) }, Checkpoint { round: 5, created_at: 1_766_300_112_500, bytes: 415_744, eval: None }]);
    write(dir, "Promote", &[Promote { round: Some(4) }, Promote { round: None }]);
    write(dir, "InferRequest", &[
        InferRequest { round: Some(4), op: InferOp::Neighbors { query: "cat".into(), k: 8 } },
        InferRequest { round: None, op: InferOp::Similarity { a: "cat".into(), b: "dog".into() } },
        InferRequest { round: None, op: InferOp::Project { words: Some(vec!["cat".into(), "red".into()]), limit: 200 } },
        InferRequest { round: Some(2), op: InferOp::Project { words: None, limit: 150 } },
        InferRequest { round: None, op: InferOp::Classify { text: "I feel great".into() } },
        InferRequest { round: Some(5), op: InferOp::Generate { prompt: "Once upon".into(), max_tokens: 64, temperature: 0.8, top_k: 40, seed: 7 } },
        InferRequest { round: None, op: InferOp::Perplexity { text: "The end.".into() } },
    ]);
    write(dir, "InferResponse", &[
        InferResponse::Neighbors { round: 4, items: vec![Scored { item: "dog".into(), score: 0.875 }, Scored { item: "horse".into(), score: 0.75 }] },
        InferResponse::Similarity { round: 4, score: 0.5 },
        InferResponse::Project { round: 4, points: vec![Point2 { item: "cat".into(), x: 0.5, y: -1.25, category: Some("animals".into()) }, Point2 { item: "the".into(), x: 0.0, y: 0.0, category: None }] },
        InferResponse::Classify { round: 4, labels: vec![Scored { item: "emotions".into(), score: 0.75 }, Scored { item: "colors".into(), score: 0.25 }] },
        InferResponse::Generate { round: 5, text: " a time there was a cat.".into(), tokens: 8, tokens_per_sec: 412.5 },
        InferResponse::Perplexity { round: 5, value: 25.75, tokens: 4 },
    ]);
    write(dir, "Event", &[
        Event::NodeUpdated { node: node() },
        Event::NodeRemoved { node_id: "n_2".into() },
        Event::RunUpdated { run: run() },
        Event::RoundCompleted { run_id: "r_1".into(), round: round_record() },
        Event::Metrics { points: metric_points() },
        Event::EnrollCodeUsed { code: "BCDF-****".into(), node_id: "n_7f3a".into() },
        Event::Activity { item: activity()[0].clone() },
    ]);
    write(dir, "ActivityItem", &activity());
    write(dir, "SeriesSet", &[
        SeriesSet {
            series: vec![
                Series {
                    name: "train/loss".into(),
                    node_id: Some("n_7f3a".into()),
                    points: vec![SeriesPoint { step: 50, value: 4.5, min: 4.25, max: 4.75 }, SeriesPoint { step: 100, value: 3.5, min: 3.25, max: 4.0 }],
                    total_points: 100,
                    downsampled: true,
                    last_seq: 1234,
                },
                Series { name: "eval/holdout_loss".into(), node_id: None, points: vec![SeriesPoint { step: 100, value: 3.75, min: 3.75, max: 3.75 }], total_points: 1, downsampled: false, last_seq: 1200 },
            ],
        },
        SeriesSet { series: vec![] },
    ]);
    // Pages: one with a next cursor and a total, one last page without a total.
    write(dir, "PageNode", &[Page { items: vec![node(), node_bare()], next_cursor: Some("c_2".into()), total: Some(7) }, Page { items: vec![], next_cursor: None, total: None }]);
    write(dir, "PageString", &[Page { items: vec!["cpu".to_string(), "docker".to_string()], next_cursor: None, total: Some(2) }]);
    write(dir, "PageRun", &[Page { items: run_states(), next_cursor: Some("c_r".into()), total: None }]);
    write(dir, "PageTemplate", &[Page { items: vec![Template { id: "audio-cnn".into(), family: TemplateFamily::Audio, spec: spec_audio(), ..tpl_design("audio-cnn") }], next_cursor: None, total: Some(1) }]);
    // Agent protocol: not used by the app, kept for completeness of the mirror.
    write(dir, "EnrollRequest", &[
        EnrollRequest { code: "BCDF-GHJK".into(), name: "agent-1".into(), hardware: hardware(), calibration: Some(calibration()), agent_version: "0.1.0".into(), labels: vec!["gpu".into(), "lab".into()], engines: engines() },
        EnrollRequest { code: "BCDF-GHJK".into(), name: "agent-2".into(), hardware: hardware(), calibration: None, agent_version: "0.1.0".into(), labels: vec![], engines: vec![] },
    ]);
    write(dir, "AgentEngines", &[AgentEngines { engines: engines(), calibration: Some(calibration()) }, AgentEngines { engines: vec![], calibration: None }]);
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
        engine: EngineKind::Native,
        device: None,
    }, WorkUnit {
        id: "w_10".into(),
        architecture: spec_llama(),
        recipe: recipe_lm_pytorch(),
        num_labels: Some(4),
        engine: EngineKind::Pytorch,
        device: Some("cuda:0".into()),
        ..work_unit_base()
    }]);
    write(dir, "WorkMetrics", &[WorkMetrics { points: vec![StepPoint { step: 1, loss: 4.5, lr: 0.01, examples_per_sec: 512.5, t: 1 }], system: Some(sample_system(1)) }, WorkMetrics { points: vec![], system: None }]);
    write(dir, "WorkLeaseResponse", &[WorkLeaseResponse { keep_going: true }]);
    write(dir, "WorkResultMeta", &[
        WorkResultMeta { examples: 6400, steps: 50, final_loss: 2.25, duration_ms: 12_000, engine: EngineKind::Native, device: None, tokens: None, train_ms: None },
        WorkResultMeta { examples: 640, steps: 50, final_loss: 3.25, duration_ms: 12_000, engine: EngineKind::Pytorch, device: Some("mps".into()), tokens: Some(163_840), train_ms: Some(1_500) },
    ]);
    write(dir, "WorkFailure", &[WorkFailure { error: "out of memory".into() }]);
    println!("fixtures written to {}", dir.display());
}
