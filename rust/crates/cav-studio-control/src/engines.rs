//! Which engine and device each member trains with (docs/API.md § Engines),
//! and the speed estimates that balance a round's batch between members.

use cav_studio_proto::{Device, DeviceKind, EngineChoice, EngineInfo, EngineKind, Node, Task};

/// The engine and device a node trains a unit with, or why it cannot.
pub type Assignment = Result<(EngineKind, String), String>;

/// The node's engines, with `native` added when the agent did not list it
/// (v1 agents list none): every agent has the native engine on its CPU.
pub fn normalized(engines: Vec<EngineInfo>, node_cpu_gflops: Option<f64>) -> Vec<EngineInfo> {
    let mut out = engines;
    if !out.iter().any(|e| e.kind == EngineKind::Native) {
        out.insert(
            0,
            EngineInfo {
                kind: EngineKind::Native,
                version: String::new(),
                devices: vec![Device {
                    kind: DeviceKind::Cpu,
                    id: "cpu".into(),
                    name: "CPU".into(),
                    mem_bytes: None,
                    tflops: node_cpu_gflops.map(|g| g / 1000.0),
                }],
            },
        );
    }
    out
}

fn engine(node: &Node, kind: EngineKind) -> Option<&EngineInfo> {
    node.engines.iter().find(|e| e.kind == kind)
}

/// The first accelerator (non-CPU device) of the node's PyTorch engine.
pub fn torch_accelerator(node: &Node) -> Option<&Device> {
    engine(node, EngineKind::Pytorch)?
        .devices
        .iter()
        .find(|d| d.kind != DeviceKind::Cpu)
}

/// Whether any engine of the node has a non-CPU device.
pub fn has_accelerator(node: &Node) -> bool {
    node.engines
        .iter()
        .any(|e| e.devices.iter().any(|d| d.kind != DeviceKind::Cpu))
}

/// Whether the node can run `kind` (native always).
pub fn has_engine(node: &Node, kind: EngineKind) -> bool {
    kind == EngineKind::Native || engine(node, kind).is_some()
}

/// Picks the engine and device of a member from the recipe's choice, the
/// engines that can train the spec (`None` = no limit) and the node's
/// engines.
pub fn assign(choice: EngineChoice, allowed: Option<&[EngineKind]>, node: &Node) -> Assignment {
    let may = |k: EngineKind| allowed.is_none_or(|a| a.contains(&k));
    let torch = engine(node, EngineKind::Pytorch);
    let torch_device = |t: &EngineInfo| {
        t.devices
            .iter()
            .find(|d| d.kind != DeviceKind::Cpu)
            .or(t.devices.first())
            .map(|d| d.id.clone())
            .unwrap_or_else(|| "cpu".into())
    };
    match choice {
        EngineChoice::Native => {
            if may(EngineKind::Native) {
                Ok((EngineKind::Native, "cpu".into()))
            } else {
                Err("the architecture can only be trained with PyTorch".into())
            }
        }
        EngineChoice::Pytorch => match (may(EngineKind::Pytorch), torch) {
            (false, _) => Err("the architecture cannot be trained with PyTorch".into()),
            (true, None) => Err(format!("node {} has no PyTorch engine", node.name)),
            (true, Some(t)) => Ok((EngineKind::Pytorch, torch_device(t))),
        },
        EngineChoice::Auto => {
            if may(EngineKind::Pytorch)
                && let Some(d) = torch_accelerator(node)
            {
                return Ok((EngineKind::Pytorch, d.id.clone()));
            }
            if may(EngineKind::Native) {
                return Ok((EngineKind::Native, "cpu".into()));
            }
            match (may(EngineKind::Pytorch), torch) {
                (true, Some(t)) => Ok((EngineKind::Pytorch, torch_device(t))),
                (true, None) => Err(format!(
                    "the architecture needs PyTorch and node {} has none",
                    node.name
                )),
                (false, _) => Err("no engine can train the architecture".into()),
            }
        }
    }
}

/// Checks at run creation that the recipe's engine can train the spec.
pub fn check_choice(choice: EngineChoice, allowed: &[EngineKind]) -> Result<(), String> {
    if allowed.is_empty() {
        return Err(
            "this architecture is for design and analysis only: no engine trains it yet".into(),
        );
    }
    match choice {
        EngineChoice::Native if !allowed.contains(&EngineKind::Native) => {
            Err("the native engine cannot train this architecture; use pytorch or auto".into())
        }
        EngineChoice::Pytorch if !allowed.contains(&EngineKind::Pytorch) => {
            Err("PyTorch cannot train this architecture; use native or auto".into())
        }
        _ => Ok(()),
    }
}

/// Prior throughput (FLOP/s, relative) of `node` training with `engine` on
/// `device`: the device's measured TFLOPS, else the calibration's.
pub fn prior_flops(node: &Node, engine_kind: EngineKind, device: &str) -> Option<f64> {
    let cal = node.calibration.as_ref();
    let dev = engine(node, engine_kind).and_then(|e| e.devices.iter().find(|d| d.id == device));
    if let Some(t) = dev.and_then(|d| d.tflops).filter(|t| *t > 0.0) {
        return Some(t * 1e12);
    }
    let on_accelerator = dev.is_some_and(|d| d.kind != DeviceKind::Cpu);
    if on_accelerator {
        cal.and_then(|c| c.accelerator_tflops)
            .filter(|t| *t > 0.0)
            .map(|t| t * 1e12)
    } else {
        cal.map(|c| c.cpu_gflops * 1e9).filter(|g| *g > 0.0)
    }
}

/// Speeds for `plan::split_batch`, all in one unit: measured examples/s
/// where known; for the others, their prior FLOP/s scaled by the median
/// measured-speed/prior ratio. With nothing measured, the priors themselves.
/// `None` where neither exists (the split uses the mean of the others).
pub fn balance_speeds(measured: &[Option<f64>], priors: &[Option<f64>]) -> Vec<Option<f64>> {
    let mut ratios: Vec<f64> = measured
        .iter()
        .zip(priors)
        .filter_map(|(m, p)| match (m, p) {
            (Some(m), Some(p)) if *m > 0.0 && *p > 0.0 => Some(m / p),
            _ => None,
        })
        .collect();
    let any_measured = measured.iter().any(|m| m.is_some_and(|v| v > 0.0));
    if !any_measured {
        return priors.to_vec();
    }
    ratios.sort_by(|a, b| a.total_cmp(b));
    let ratio = (!ratios.is_empty()).then(|| ratios[ratios.len() / 2]);
    measured
        .iter()
        .zip(priors)
        .map(|(m, p)| match (m, p, ratio) {
            (Some(m), _, _) if *m > 0.0 => Some(*m),
            (_, Some(p), Some(r)) => Some(p * r),
            _ => None,
        })
        .collect()
}

/// Exponential moving average of a member's speed (half old, half new), so
/// one slow round (a busy machine) does not swing the next split.
pub fn smooth(old: Option<f64>, new: f64) -> f64 {
    match old {
        Some(o) if o > 0.0 && new > 0.0 => 0.5 * o + 0.5 * new,
        _ => new,
    }
}

/// Tokens per second of a member: its count of tokens over its time
/// (`time_ms`: the steps' time, else the unit's), else examples/s × the
/// window length (language models only).
pub fn tokens_per_sec(
    task: Task,
    seq_len: Option<u32>,
    tokens: Option<u64>,
    examples_per_sec: f64,
    time_ms: u64,
) -> Option<f64> {
    if task != Task::CausalLm {
        return None;
    }
    match tokens {
        Some(t) if time_ms > 0 => Some(t as f64 * 1000.0 / time_ms as f64),
        _ => seq_len.map(|s| examples_per_sec * s as f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_studio_proto::{Calibration, Hardware, NodeState};

    fn node(engines: Vec<EngineInfo>) -> Node {
        Node {
            id: "nd_a".into(),
            name: "a".into(),
            labels: vec![],
            state: NodeState::Online,
            hardware: Hardware {
                os: "linux".into(),
                arch: "x86_64".into(),
                hostname: "a".into(),
                cpus: 8,
                mem_total_bytes: 1 << 34,
                gpus: vec![],
                container: false,
            },
            calibration: Some(Calibration {
                cpu_gflops: 100.0,
                accelerator_tflops: Some(20.0),
                download_mbps: None,
                latency_ms: None,
                measured_at: 0,
            }),
            agent_version: "test".into(),
            enrolled_at: 0,
            last_seen: 0,
            system: None,
            work: None,
            engines: normalized(engines, Some(100.0)),
        }
    }

    fn torch(devices: &[(DeviceKind, &str)]) -> EngineInfo {
        EngineInfo {
            kind: EngineKind::Pytorch,
            version: "torch 2".into(),
            devices: devices
                .iter()
                .map(|(k, id)| Device {
                    kind: *k,
                    id: id.to_string(),
                    name: id.to_string(),
                    mem_bytes: None,
                    tflops: None,
                })
                .collect(),
        }
    }

    const BOTH: &[EngineKind] = &[EngineKind::Native, EngineKind::Pytorch];

    #[test]
    fn auto_takes_a_gpu_through_pytorch_and_else_native() {
        let gpu = node(vec![torch(&[
            (DeviceKind::Cpu, "cpu"),
            (DeviceKind::Cuda, "cuda:0"),
        ])]);
        let cpu_torch = node(vec![torch(&[(DeviceKind::Cpu, "cpu")])]);
        let plain = node(vec![]);
        assert_eq!(
            assign(EngineChoice::Auto, Some(BOTH), &gpu),
            Ok((EngineKind::Pytorch, "cuda:0".into()))
        );
        assert_eq!(
            assign(EngineChoice::Auto, Some(BOTH), &cpu_torch),
            Ok((EngineKind::Native, "cpu".into()))
        );
        assert_eq!(
            assign(EngineChoice::Auto, None, &plain),
            Ok((EngineKind::Native, "cpu".into()))
        );
        // A spec only native trains stays native even on a GPU node.
        assert_eq!(
            assign(EngineChoice::Auto, Some(&[EngineKind::Native]), &gpu),
            Ok((EngineKind::Native, "cpu".into()))
        );
        // A PyTorch-only spec uses PyTorch on CPU, and skips nodes without it.
        assert_eq!(
            assign(EngineChoice::Auto, Some(&[EngineKind::Pytorch]), &cpu_torch),
            Ok((EngineKind::Pytorch, "cpu".into()))
        );
        assert!(assign(EngineChoice::Auto, Some(&[EngineKind::Pytorch]), &plain).is_err());
    }

    #[test]
    fn explicit_choices_are_respected() {
        let gpu = node(vec![torch(&[(DeviceKind::Mps, "mps")])]);
        let plain = node(vec![]);
        assert_eq!(
            assign(EngineChoice::Native, Some(BOTH), &gpu),
            Ok((EngineKind::Native, "cpu".into()))
        );
        assert_eq!(
            assign(EngineChoice::Pytorch, Some(BOTH), &gpu),
            Ok((EngineKind::Pytorch, "mps".into()))
        );
        assert!(assign(EngineChoice::Pytorch, Some(BOTH), &plain).is_err());
        assert!(assign(EngineChoice::Native, Some(&[EngineKind::Pytorch]), &gpu).is_err());
        assert!(check_choice(EngineChoice::Auto, &[]).is_err());
        assert!(check_choice(EngineChoice::Native, &[EngineKind::Pytorch]).is_err());
        assert!(check_choice(EngineChoice::Pytorch, &[EngineKind::Native]).is_err());
        assert!(check_choice(EngineChoice::Auto, &[EngineKind::Native]).is_ok());
    }

    #[test]
    fn normalized_adds_native_once() {
        let n = node(vec![torch(&[(DeviceKind::Cuda, "cuda:0")])]);
        assert_eq!(n.engines.len(), 2);
        assert_eq!(n.engines[0].kind, EngineKind::Native);
        let again = normalized(n.engines.clone(), None);
        assert_eq!(again.len(), 2);
        assert!(has_accelerator(&n));
        assert!(!has_accelerator(&node(vec![])));
    }

    #[test]
    fn priors_fill_in_unmeasured_members() {
        // Nothing measured: the priors split the batch (GPU 20 TFLOPS vs CPU 100 GFLOPS).
        let gpu = node(vec![torch(&[(DeviceKind::Cuda, "cuda:0")])]);
        let p_gpu = prior_flops(&gpu, EngineKind::Pytorch, "cuda:0").unwrap();
        let p_cpu = prior_flops(&gpu, EngineKind::Native, "cpu").unwrap();
        assert!((p_gpu / p_cpu - 200.0).abs() < 1e-9);
        let s = balance_speeds(&[None, None], &[Some(p_gpu), Some(p_cpu)]);
        assert_eq!(s, vec![Some(p_gpu), Some(p_cpu)]);
        // One measured: the other is its prior × the measured ratio.
        let s = balance_speeds(&[Some(1000.0), None], &[Some(2e13), Some(1e11)]);
        assert_eq!(s[0], Some(1000.0));
        assert!((s[1].unwrap() - 5.0).abs() < 1e-9);
        // Neither prior nor measure: left to the mean.
        let s = balance_speeds(&[Some(10.0), None], &[None, None]);
        assert_eq!(s, vec![Some(10.0), None]);
        assert_eq!(smooth(Some(10.0), 20.0), 15.0);
        assert_eq!(smooth(None, 20.0), 20.0);
    }

    #[test]
    fn tokens_per_sec_is_for_language_models() {
        assert_eq!(
            tokens_per_sec(Task::CausalLm, Some(256), Some(51_200), 0.0, 1000),
            Some(51_200.0)
        );
        assert_eq!(
            tokens_per_sec(Task::CausalLm, Some(256), None, 4.0, 1000),
            Some(1024.0)
        );
        assert_eq!(
            tokens_per_sec(Task::EmbeddingSgns, Some(256), None, 4.0, 1000),
            None
        );
    }
}
