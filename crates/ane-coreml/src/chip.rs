//! Apple Silicon (`M1–M5`, Base/Pro/Max/Ultra) detection and auto-tuning profiles.

use std::process::Command;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

const BYTES_PER_GIB: u64 = 1024 * 1024 * 1024;

/// Apple Silicon generation family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChipGeneration {
    M1,
    M2,
    M3,
    M4,
    M5,
    Unknown,
}

/// Apple Silicon SKU tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChipTier {
    Base,
    Pro,
    Max,
    Ultra,
    Unknown,
}

/// Hardware profile and auto-tuned runtime defaults for the host Apple Silicon chip.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChipProfile {
    pub chip_name: String,
    pub generation: ChipGeneration,
    pub tier: ChipTier,
    pub memory_gb: u64,
    pub cpu_cores: usize,
    pub macos_version: String,
    pub macos_major: u32,
    pub supports_multifunction: bool,
    pub ane_tops_estimate: f32,
    pub recommended_pool_size: usize,
    pub recommended_batch_size: usize,
}

/// Build a [`ChipProfile`] purely from raw hardware/OS strings and counts.
pub fn build_chip_profile(
    chip_name: &str,
    memory_bytes: u64,
    cpu_cores: usize,
    macos_version: &str,
) -> ChipProfile {
    let trimmed_name = chip_name.trim();
    let trimmed_macos = macos_version.trim();

    let (generation, tier) = parse_chip_identity(trimmed_name);
    let memory_gb = memory_bytes / BYTES_PER_GIB;
    let macos_major = parse_macos_major(trimmed_macos);
    let supports_multifunction = macos_major >= 15;
    let ane_tops_estimate = estimate_ane_tops(generation, tier);
    let recommended_pool_size = recommend_pool_size(tier).clamp(1, 8);
    let recommended_batch_size = if generation == ChipGeneration::M1 && memory_gb <= 8 {
        4
    } else {
        8
    };

    ChipProfile {
        chip_name: trimmed_name.to_string(),
        generation,
        tier,
        memory_gb,
        cpu_cores,
        macos_version: trimmed_macos.to_string(),
        macos_major,
        supports_multifunction,
        ane_tops_estimate,
        recommended_pool_size,
        recommended_batch_size,
    }
}

/// Detect and cache the host machine's [`ChipProfile`] via `sysctl`.
///
/// Never panics; missing or unparseable `sysctl` fields fall back gracefully.
pub fn detect_chip_profile() -> &'static ChipProfile {
    static PROFILE: OnceLock<ChipProfile> = OnceLock::new();
    PROFILE.get_or_init(|| {
        let chip_name = sysctl_value("machdep.cpu.brand_string")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown".to_string());
        let memory_bytes = sysctl_value("hw.memsize")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(0);
        let cpu_cores = sysctl_value("hw.ncpu")
            .and_then(|s| s.parse::<usize>().ok())
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(0);
        let macos_version = sysctl_value("kern.osproductversion").unwrap_or_default();

        build_chip_profile(&chip_name, memory_bytes, cpu_cores, &macos_version)
    })
}

fn parse_chip_identity(chip_name: &str) -> (ChipGeneration, ChipTier) {
    let lower = chip_name.to_ascii_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .collect();

    let generation = if tokens.contains(&"m5") {
        ChipGeneration::M5
    } else if tokens.contains(&"m4") {
        ChipGeneration::M4
    } else if tokens.contains(&"m3") {
        ChipGeneration::M3
    } else if tokens.contains(&"m2") {
        ChipGeneration::M2
    } else if tokens.contains(&"m1") {
        ChipGeneration::M1
    } else {
        ChipGeneration::Unknown
    };

    let tier = if generation == ChipGeneration::Unknown {
        ChipTier::Unknown
    } else if tokens.contains(&"ultra") {
        ChipTier::Ultra
    } else if tokens.contains(&"max") {
        ChipTier::Max
    } else if tokens.contains(&"pro") {
        ChipTier::Pro
    } else {
        ChipTier::Base
    };

    (generation, tier)
}

fn parse_macos_major(version: &str) -> u32 {
    version
        .split('.')
        .next()
        .and_then(|lead| lead.trim().parse::<u32>().ok())
        .unwrap_or(0)
}

fn estimate_ane_tops(generation: ChipGeneration, tier: ChipTier) -> f32 {
    let is_ultra = tier == ChipTier::Ultra;
    match generation {
        ChipGeneration::M1 => {
            if is_ultra {
                22.0
            } else {
                11.0
            }
        }
        ChipGeneration::M2 => {
            if is_ultra {
                31.6
            } else {
                15.8
            }
        }
        ChipGeneration::M3 => {
            if is_ultra {
                36.0
            } else {
                18.0
            }
        }
        ChipGeneration::M4 => {
            if is_ultra {
                76.0
            } else {
                38.0
            }
        }
        ChipGeneration::M5 => {
            if is_ultra {
                90.0
            } else {
                45.0
            }
        }
        ChipGeneration::Unknown => 0.0,
    }
}

fn recommend_pool_size(tier: ChipTier) -> usize {
    match tier {
        ChipTier::Base | ChipTier::Unknown => 2,
        ChipTier::Pro => 3,
        ChipTier::Max | ChipTier::Ultra => 4,
    }
}

fn sysctl_value(key: &str) -> Option<String> {
    let output = Command::new("sysctl").args(["-n", key]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Some(text)
}
