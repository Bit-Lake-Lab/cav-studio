//! What the agent reports about its machine: hardware and system samples.

use std::sync::Mutex;

use cav_studio_proto::{Gpu, Hardware, SystemSample};
use sysinfo::System;

pub struct SysProbe {
    sys: Mutex<Option<System>>,
}

impl Default for SysProbe {
    fn default() -> Self {
        Self::new()
    }
}

impl SysProbe {
    pub fn new() -> SysProbe {
        let sys = System::new().ok().map(|mut s| {
            s.refresh_cpu_usage();
            s.refresh_memory();
            s
        });
        SysProbe {
            sys: Mutex::new(sys),
        }
    }

    /// Memory (used, total), honoring a container's cgroup limit.
    fn memory(s: &System) -> (u64, u64) {
        if let Some(c) = s.cgroup_limits()
            && c.total_memory > 0
            && c.total_memory < s.total_memory()
        {
            return (c.total_memory.saturating_sub(c.free_memory), c.total_memory);
        }
        (s.used_memory(), s.total_memory())
    }

    pub fn sample(&self) -> SystemSample {
        let t = crate::util::now_ms();
        let mut guard = self.sys.lock().unwrap_or_else(|p| p.into_inner());
        let Some(s) = guard.as_mut() else {
            return SystemSample {
                cpu_pct: 0.0,
                mem_used_bytes: 0,
                mem_total_bytes: 0,
                load1: None,
                t,
            };
        };
        s.refresh_cpu_usage();
        s.refresh_memory();
        let (used, total) = Self::memory(s);
        SystemSample {
            cpu_pct: s.global_cpu_usage(),
            mem_used_bytes: used,
            mem_total_bytes: total,
            load1: System::load_average().ok().map(|l| l.one as f32),
            t,
        }
    }

    pub fn hardware(&self) -> Hardware {
        let total = {
            let guard = self.sys.lock().unwrap_or_else(|p| p.into_inner());
            guard.as_ref().map(|s| Self::memory(s).1).unwrap_or(0)
        };
        let gpus = sysinfo::Gpus::new_with_refreshed_list()
            .map(|g| {
                g.iter()
                    .map(|g| Gpu {
                        name: g.model().unwrap_or("GPU").to_string(),
                        vendor: g.vendor().unwrap_or("").to_string(),
                        mem_bytes: g.total_memory(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        Hardware {
            os: std::env::consts::OS.to_string(),
            arch: std::env::consts::ARCH.to_string(),
            hostname: System::host_name()
                .ok()
                .or_else(|| std::env::var("HOSTNAME").ok())
                .unwrap_or_else(|| "unknown".into()),
            cpus: std::thread::available_parallelism()
                .map(|n| n.get() as u32)
                .unwrap_or(1),
            mem_total_bytes: total,
            gpus,
            container: in_container(),
        }
    }
}

/// The CPU's model name and the machine's memory, for the native engine's device.
pub fn cpu_name_and_memory() -> (Option<String>, Option<u64>) {
    let Ok(mut s) = System::new() else {
        return (None, None);
    };
    s.refresh_cpu_list(sysinfo::CpuRefreshKind::nothing());
    s.refresh_memory();
    let name = s
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .filter(|b| !b.is_empty());
    let (_, total) = SysProbe::memory(&s);
    (name, (total > 0).then_some(total))
}

/// True inside Docker, Podman, Kubernetes or another container runtime.
pub fn in_container() -> bool {
    if std::path::Path::new("/.dockerenv").exists()
        || std::path::Path::new("/run/.containerenv").exists()
        || std::env::var_os("container").is_some()
        || std::env::var_os("KUBERNETES_SERVICE_HOST").is_some()
    {
        return true;
    }
    std::fs::read_to_string("/proc/1/cgroup")
        .map(|c| {
            ["docker", "kubepods", "containerd", "libpod", "lxc"]
                .iter()
                .any(|k| c.contains(k))
        })
        .unwrap_or(false)
}
