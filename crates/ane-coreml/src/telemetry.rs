//! Lightweight GPU utilization & memory telemetry via `ioreg`.

use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use crate::power::PowerSampler;

/// Point-in-time snapshot of Apple Silicon GPU statistics from `IOAccelerator`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GpuSnapshot {
    pub device_util_pct: Option<f64>,
    pub renderer_util_pct: Option<f64>,
    pub tiler_util_pct: Option<f64>,
    pub in_use_memory_bytes: Option<u64>,
    pub alloc_memory_bytes: Option<u64>,
    #[serde(default)]
    pub gpu_power_watts: Option<f64>,
}

/// Query `ioreg -r -c IOAccelerator -d 1` and parse `PerformanceStatistics`.
///
/// Never panics: if `ioreg` is unavailable or returns unexpected output, missing
/// fields are returned as `None`.
pub fn sample_gpu_telemetry() -> GpuSnapshot {
    let output = match Command::new("ioreg")
        .args(["-r", "-c", "IOAccelerator", "-d", "1"])
        .output()
    {
        Ok(out) if out.status.success() => out,
        _ => return GpuSnapshot::default(),
    };

    let stdout = String::from_utf8_lossy(&output.stdout);
    parse_ioreg_gpu_output(&stdout)
}

/// Query `ioreg` GPU telemetry and measure average GPU power over `window` via `IOReport`.
pub fn sample_gpu_telemetry_with_power(window: Duration) -> GpuSnapshot {
    let mut snap = sample_gpu_telemetry();
    snap.gpu_power_watts = PowerSampler::measure_gpu_power(window);
    snap
}

/// Parse the `PerformanceStatistics` dictionary from `ioreg -r -c IOAccelerator -d 1`.
pub fn parse_ioreg_gpu_output(text: &str) -> GpuSnapshot {
    let Some(stats) = extract_performance_statistics(text) else {
        return GpuSnapshot::default();
    };

    GpuSnapshot {
        device_util_pct: parse_stat_u64(stats, "Device Utilization %").map(|v| v as f64),
        renderer_util_pct: parse_stat_u64(stats, "Renderer Utilization %").map(|v| v as f64),
        tiler_util_pct: parse_stat_u64(stats, "Tiler Utilization %").map(|v| v as f64),
        in_use_memory_bytes: parse_stat_u64(stats, "In use system memory"),
        alloc_memory_bytes: parse_stat_u64(stats, "Alloc system memory"),
        gpu_power_watts: None,
    }
}

fn extract_performance_statistics(text: &str) -> Option<&str> {
    let marker = "\"PerformanceStatistics\" = {";
    let start = text.find(marker)? + marker.len();
    let rest = &text[start..];
    let end = rest.find('}')?;
    Some(&rest[..end])
}

/// Match an exact `"<key>"=<digits>` pair inside a flat `PerformanceStatistics` dict.
fn parse_stat_u64(stats: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\"=");
    let pos = stats.find(&needle)?;
    let rest = stats[pos + needle.len()..].trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_apple_m4_performance_statistics() {
        let sample = r#"
+-o AGXAcceleratorG16G  <class AGXAcceleratorG16G, id 0x100000406>
    {
      "model" = "Apple M4"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=9283584000,"Tiler Utilization %"=31,"recoveryCount"=0,"lastRecoveryTime"=0,"Renderer Utilization %"=30,"TiledSceneBytes"=1474560,"Device Utilization %"=31,"SplitSceneCount"=0,"Allocated PB Size"=153747456,"In use system memory"=1528971264}
      "IOMatchCategory" = "IOAccelerator"
    }
"#;
        let snap = parse_ioreg_gpu_output(sample);
        assert_eq!(snap.device_util_pct, Some(31.0));
        assert_eq!(snap.renderer_util_pct, Some(30.0));
        assert_eq!(snap.tiler_util_pct, Some(31.0));
        assert_eq!(snap.in_use_memory_bytes, Some(1_528_971_264));
        assert_eq!(snap.alloc_memory_bytes, Some(9_283_584_000));
    }

    #[test]
    fn handles_missing_or_empty_output() {
        assert_eq!(parse_ioreg_gpu_output(""), GpuSnapshot::default());
        assert_eq!(
            parse_ioreg_gpu_output("\"PerformanceStatistics\" = {}"),
            GpuSnapshot::default()
        );
    }

    #[test]
    fn live_sample_does_not_panic() {
        let _snap = sample_gpu_telemetry();
    }
}
