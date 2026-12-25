//! `MLComputePlan` auditing for CoreML ML Program models.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use block2::RcBlock;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyClass, ProtocolObject};
use objc2::ClassType;
use objc2_core_ml::{
    MLCPUComputeDevice, MLComputeDeviceProtocol, MLComputePlan, MLGPUComputeDevice,
    MLModelConfiguration, MLModelStructureProgramBlock, MLNeuralEngineComputeDevice,
};
use objc2_foundation::{NSError, NSObjectProtocol, NSString, NSURL};
use serde::{Deserialize, Serialize};

use crate::{ensure_compiled_model, ComputeTarget};

/// Summary of `MLComputePlan` device placement and estimated cost across an ML Program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComputePlanReport {
    pub model_path: String,
    pub compute_target: String,
    pub total_ops: usize,
    pub ane_ops: usize,
    pub cpu_ops: usize,
    pub gpu_ops: usize,
    pub unknown_ops: usize,
    pub ane_op_pct: f64,
    pub cpu_op_pct: f64,
    pub gpu_op_pct: f64,
    pub ane_cost_pct: f64,
    pub cpu_cost_pct: f64,
    pub gpu_cost_pct: f64,
    pub top_cpu_fallback_ops: Vec<String>,
    pub preferred_device_summary: String,
}

#[derive(Default)]
struct AuditAccumulator {
    total_ops: usize,
    ane_ops: usize,
    cpu_ops: usize,
    gpu_ops: usize,
    unknown_ops: usize,
    ane_cost: f64,
    cpu_cost: f64,
    gpu_cost: f64,
    unknown_cost: f64,
    cpu_fallback_stats: HashMap<String, (usize, f64)>,
}

/// Audit a CoreML model (`.mlpackage`, `.mlmodel`, or compiled `.mlmodelc`) using `MLComputePlan`.
pub fn audit_model(
    compiled_or_pkg_path: &Path,
    target: ComputeTarget,
) -> Result<ComputePlanReport> {
    audit_model_function(compiled_or_pkg_path, target, None)
}

/// Process-wide mutex serializing `MLComputePlan` calls.
///
/// CoreML's `MLComputePlan.loadContentsOfURL_configuration_completionHandler` is not safe for
/// concurrent in-process calls on macOS (concurrent invocations can return degenerate plans where
/// every op is unscheduled: `0/0`).
static AUDIT_LOCK: Mutex<()> = Mutex::new(());

/// Audit a specific function of a CoreML model (or its default function when `function_name` is `None`)
/// using `MLComputePlan`.
pub fn audit_model_function(
    compiled_or_pkg_path: &Path,
    target: ComputeTarget,
    function_name: Option<&str>,
) -> Result<ComputePlanReport> {
    if AnyClass::get(c"MLComputePlan").is_none() {
        bail!("MLComputePlan is unavailable on this macOS/CoreML runtime");
    }

    let compiled_path = ensure_compiled_model(compiled_or_pkg_path)?;
    let _audit_guard = AUDIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    for attempt in 0..2 {
        match audit_model_function_once(&compiled_path, target, function_name) {
            Ok(report) if report.total_ops == 0 && report.unknown_ops > 0 => {
                if attempt == 0 {
                    let pruned = prune_poisoned_e5rt_audit_bundles(false);
                    if pruned == 0 {
                        prune_poisoned_e5rt_audit_bundles(true);
                    }
                    std::thread::sleep(Duration::from_millis(150));
                    continue;
                }
                bail!(
                    "MLComputePlan returned degenerate all-unscheduled plan (0 scheduled, {} unknown) for {} (function={:?})",
                    report.unknown_ops,
                    compiled_path.display(),
                    function_name
                );
            }
            Ok(report) => return Ok(report),
            Err(err) => {
                let is_transient = err
                    .to_string()
                    .to_ascii_lowercase()
                    .contains("internal failure");
                if attempt == 0 && is_transient {
                    prune_poisoned_e5rt_audit_bundles(true);
                    std::thread::sleep(Duration::from_millis(150));
                    continue;
                }
                return Err(err);
            }
        }
    }

    unreachable!("audit retry loop always returns on attempt 1")
}

fn audit_model_function_once(
    compiled_path: &Path,
    target: ComputeTarget,
    function_name: Option<&str>,
) -> Result<ComputePlanReport> {
    let model_path_str = compiled_path.display().to_string();
    let compute_target_str = target.to_string();
    let fn_name_owned = function_name.map(str::to_string);

    let (tx, rx) = mpsc::channel::<Result<ComputePlanReport>>();
    let tx_slot = Mutex::new(Some(tx));

    autoreleasepool(|_| {
        let config = unsafe { MLModelConfiguration::new() };
        unsafe {
            config.setComputeUnits(target.as_ml_compute_units());
            if let Some(ref fn_name) = fn_name_owned {
                let fn_ns = NSString::from_str(fn_name);
                config.setFunctionName(Some(&fn_ns));
            }
        }

        let path_ns = NSString::from_str(&model_path_str);
        let url = NSURL::fileURLWithPath_isDirectory(&path_ns, true);

        let report_model_path = model_path_str.clone();
        let report_target = compute_target_str.clone();
        let report_fn_name = fn_name_owned.clone();

        let handler = RcBlock::new(move |plan_ptr: *mut MLComputePlan, err_ptr: *mut NSError| {
            let result = autoreleasepool(|_| -> Result<ComputePlanReport> {
                if !err_ptr.is_null() {
                    let err = unsafe { &*err_ptr };
                    bail!(
                        "MLComputePlan failed to load {} (function={:?}): {}",
                        report_model_path,
                        report_fn_name,
                        err.localizedDescription()
                    );
                }
                if plan_ptr.is_null() {
                    bail!(
                        "MLComputePlan returned null plan and null error for {} (function={:?})",
                        report_model_path,
                        report_fn_name
                    );
                }

                let plan = unsafe { Retained::retain(plan_ptr) }
                    .context("failed to retain MLComputePlan pointer")?;

                extract_compute_plan_report(
                    &plan,
                    &report_model_path,
                    &report_target,
                    report_fn_name.as_deref(),
                )
            });

            if let Ok(mut slot) = tx_slot.lock() {
                if let Some(sender) = slot.take() {
                    let _ = sender.send(result);
                }
            }
        });

        unsafe {
            MLComputePlan::loadContentsOfURL_configuration_completionHandler(
                &url, &config, &handler,
            );
        }
    });

    rx.recv_timeout(Duration::from_secs(120))
        .context("timed out waiting for MLComputePlan completion handler")?
}

fn extract_compute_plan_report(
    plan: &MLComputePlan,
    model_path: &str,
    compute_target: &str,
    function_name: Option<&str>,
) -> Result<ComputePlanReport> {
    let structure = unsafe { plan.modelStructure() };
    let Some(program) = (unsafe { structure.program() }) else {
        let model_kind = if unsafe { structure.neuralNetwork() }.is_some() {
            "NeuralNetwork"
        } else if unsafe { structure.pipeline() }.is_some() {
            "Pipeline"
        } else {
            "unknown"
        };
        bail!(
            "MLComputePlan audit only supports ML Program models; '{}' has model structure type '{}'",
            model_path,
            model_kind
        );
    };

    let functions = unsafe { program.functions() };
    let mut acc = AuditAccumulator::default();

    if let Some(fn_name) = function_name {
        let fn_key = NSString::from_str(fn_name);
        if let Some(func) = functions.objectForKey(&fn_key) {
            let block = unsafe { func.block() };
            walk_block(plan, &block, &mut acc);
        } else {
            let (_keys, funcs) = functions.to_vecs();
            for func in funcs {
                let block = unsafe { func.block() };
                walk_block(plan, &block, &mut acc);
            }
        }
    } else {
        let (_keys, funcs) = functions.to_vecs();
        for func in funcs {
            let block = unsafe { func.block() };
            walk_block(plan, &block, &mut acc);
        }
    }

    let scheduled_ops = acc.ane_ops + acc.cpu_ops + acc.gpu_ops;
    let total_cost = acc.ane_cost + acc.cpu_cost + acc.gpu_cost + acc.unknown_cost;
    let pct_ops = |n: usize| -> f64 {
        if scheduled_ops == 0 {
            0.0
        } else {
            (n as f64) * 100.0 / (scheduled_ops as f64)
        }
    };
    let pct_cost = |c: f64| -> f64 {
        if total_cost <= 0.0 {
            0.0
        } else {
            c * 100.0 / total_cost
        }
    };

    let ane_op_pct = pct_ops(acc.ane_ops);
    let cpu_op_pct = pct_ops(acc.cpu_ops);
    let gpu_op_pct = pct_ops(acc.gpu_ops);
    let ane_cost_pct = pct_cost(acc.ane_cost);
    let cpu_cost_pct = pct_cost(acc.cpu_cost);
    let gpu_cost_pct = pct_cost(acc.gpu_cost);

    let mut cpu_ops_sorted: Vec<(String, usize, f64)> = acc
        .cpu_fallback_stats
        .into_iter()
        .map(|(name, (count, cost))| (name, count, cost))
        .collect();
    cpu_ops_sorted.sort_by(|a, b| {
        b.2.partial_cmp(&a.2)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    let top_cpu_fallback_ops = cpu_ops_sorted
        .into_iter()
        .take(10)
        .map(|(name, count, cost)| format!("{name} (ops={count}, cost={:.2}%)", pct_cost(cost)))
        .collect();

    let preferred_device_summary = format!(
        "ANE {}/{} ({:.2}% ops, {:.2}% cost) | GPU {} ({:.2}% cost) | CPU {} ({:.2}% cost) | unscheduled {}",
        acc.ane_ops,
        scheduled_ops,
        ane_op_pct,
        ane_cost_pct,
        acc.gpu_ops,
        gpu_cost_pct,
        acc.cpu_ops,
        cpu_cost_pct,
        acc.unknown_ops,
    );

    Ok(ComputePlanReport {
        model_path: model_path.to_string(),
        compute_target: compute_target.to_string(),
        total_ops: scheduled_ops,
        ane_ops: acc.ane_ops,
        cpu_ops: acc.cpu_ops,
        gpu_ops: acc.gpu_ops,
        unknown_ops: acc.unknown_ops,
        ane_op_pct,
        cpu_op_pct,
        gpu_op_pct,
        ane_cost_pct,
        cpu_cost_pct,
        gpu_cost_pct,
        top_cpu_fallback_ops,
        preferred_device_summary,
    })
}

fn walk_block(
    plan: &MLComputePlan,
    block: &MLModelStructureProgramBlock,
    acc: &mut AuditAccumulator,
) {
    let operations = unsafe { block.operations() };
    for op in operations.iter() {
        acc.total_ops += 1;

        let cost = unsafe { plan.estimatedCostOfMLProgramOperation(&op) }
            .map(|c| {
                let w = unsafe { c.weight() };
                if w.is_finite() && w > 0.0 {
                    w
                } else {
                    0.0
                }
            })
            .unwrap_or(0.0);

        match unsafe { plan.computeDeviceUsageForMLProgramOperation(&op) } {
            Some(usage) => {
                let preferred = unsafe { usage.preferredComputeDevice() };
                match classify_device(&preferred) {
                    DeviceKind::Ane => {
                        acc.ane_ops += 1;
                        acc.ane_cost += cost;
                    }
                    DeviceKind::Gpu => {
                        acc.gpu_ops += 1;
                        acc.gpu_cost += cost;
                    }
                    DeviceKind::Cpu => {
                        acc.cpu_ops += 1;
                        acc.cpu_cost += cost;
                        let op_name = unsafe { op.operatorName() }.to_string();
                        let entry = acc.cpu_fallback_stats.entry(op_name).or_insert((0, 0.0));
                        entry.0 += 1;
                        entry.1 += cost;
                    }
                    DeviceKind::Unknown => {
                        acc.unknown_ops += 1;
                        acc.unknown_cost += cost;
                    }
                }
            }
            None => {
                acc.unknown_ops += 1;
                acc.unknown_cost += cost;
            }
        }

        let nested_blocks = unsafe { op.blocks() };
        for nested in nested_blocks.iter() {
            walk_block(plan, &nested, acc);
        }
    }
}

enum DeviceKind {
    Ane,
    Gpu,
    Cpu,
    Unknown,
}

fn classify_device(device: &ProtocolObject<dyn MLComputeDeviceProtocol>) -> DeviceKind {
    if device.isKindOfClass(MLNeuralEngineComputeDevice::class()) {
        DeviceKind::Ane
    } else if device.isKindOfClass(MLGPUComputeDevice::class()) {
        DeviceKind::Gpu
    } else if device.isKindOfClass(MLCPUComputeDevice::class()) {
        DeviceKind::Cpu
    } else {
        DeviceKind::Unknown
    }
}

fn current_process_e5rt_cache_dir() -> Option<PathBuf> {
    let cache_dir = dirs::cache_dir()?;
    let exe_name = std::env::current_exe().ok()?.file_name()?.to_os_string();
    Some(
        cache_dir
            .join(exe_name)
            .join("com.apple.e5rt.e5bundlecache"),
    )
}

fn dir_has_nonempty_file(dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let path = entry.path();
        path.is_file() && fs::metadata(&path).map(|m| m.len() > 0).unwrap_or(false)
    })
}

fn is_bundle_dir(path: &Path) -> bool {
    path.is_dir()
        && path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".bundle"))
}

fn prune_poisoned_e5rt_audit_bundles(include_empty_weights: bool) -> usize {
    let Some(e5rt_root) = current_process_e5rt_cache_dir() else {
        return 0;
    };
    let removed = prune_poisoned_e5rt_audit_bundles_in_dir(&e5rt_root, include_empty_weights);
    if removed > 0 {
        tracing::warn!(
            removed,
            include_empty_weights,
            cache_dir = %e5rt_root.display(),
            "pruned poisoned E5RT MLComputePlan audit bundles before retry"
        );
    }
    removed
}

fn prune_poisoned_e5rt_audit_bundles_in_dir(
    e5rt_root: &Path,
    include_empty_weights: bool,
) -> usize {
    if !e5rt_root.is_dir() {
        return 0;
    }

    let mut removed = 0usize;
    let Ok(os_builds) = fs::read_dir(e5rt_root) else {
        return 0;
    };

    for os_build in os_builds.flatten() {
        let os_build_dir = os_build.path();
        if !os_build_dir.is_dir() {
            continue;
        }
        let Ok(model_hashes) = fs::read_dir(&os_build_dir) else {
            continue;
        };

        for model_hash in model_hashes.flatten() {
            let model_hash_dir = model_hash.path();
            if !model_hash_dir.is_dir() {
                continue;
            }
            let Ok(bundles) = fs::read_dir(&model_hash_dir) else {
                continue;
            };

            let mut removed_any_in_hash = false;
            for bundle in bundles.flatten() {
                let bundle_dir = bundle.path();
                if !is_bundle_dir(&bundle_dir) {
                    continue;
                }
                let Ok(chip_entries) = fs::read_dir(&bundle_dir) else {
                    continue;
                };

                let mut poisoned = false;
                for chip in chip_entries.flatten() {
                    let chip_dir = chip.path();
                    if !is_bundle_dir(&chip_dir) {
                        continue;
                    }
                    // Safety invariant: only inspect MLComputePlan audit bundles (which contain
                    // a `weights/` directory); never touch normal MLModel inference bundles.
                    let weights_dir = chip_dir.join("weights");
                    if !weights_dir.is_dir() {
                        continue;
                    }

                    let analytics_path = chip_dir.join("analytics.mil");
                    let analytics_bad = !analytics_path.is_file()
                        || fs::metadata(&analytics_path)
                            .map(|m| m.len() == 0)
                            .unwrap_or(true);
                    let weights_empty = !dir_has_nonempty_file(&weights_dir);

                    if analytics_bad || (include_empty_weights && weights_empty) {
                        poisoned = true;
                        break;
                    }
                }

                if poisoned && fs::remove_dir_all(&bundle_dir).is_ok() {
                    removed += 1;
                    removed_any_in_hash = true;
                }
            }

            if removed_any_in_hash {
                let _ = fs::remove_dir(&model_hash_dir);
            }
        }
    }

    removed
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_bundle(root: &Path, hash: &str, bundle: &str, chip: &str) -> PathBuf {
        let dir = root.join("26B123").join(hash).join(bundle).join(chip);
        fs::create_dir_all(&dir).expect("create chip bundle dir");
        dir
    }

    #[test]
    fn prunes_only_poisoned_e5rt_audit_bundles() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "ane-sidecar-e5rt-prune-{}-{}",
            std::process::id(),
            nonce
        ));

        // 1. Normal inference bundle (no weights/) -> always preserved.
        let normal = make_bundle(&root, "h_normal", "b1.bundle", "H16G.bundle");
        fs::write(normal.join("H16G.e5"), b"e5").unwrap();

        // 2. Healthy audit bundle (non-empty weights + non-empty analytics.mil) -> always preserved.
        let healthy = make_bundle(&root, "h_healthy", "b2.bundle", "H16G.bundle");
        fs::create_dir_all(healthy.join("weights")).unwrap();
        fs::write(healthy.join("weights/weights.bin"), b"w").unwrap();
        fs::write(healthy.join("analytics.mil"), b"mil").unwrap();

        // 3. Poisoned audit bundle (missing analytics.mil) -> removed in default pass.
        let missing_mil = make_bundle(&root, "h_missing_mil", "b3.bundle", "H15G.bundle");
        fs::create_dir_all(missing_mil.join("weights")).unwrap();
        fs::write(missing_mil.join("weights/weights.bin"), b"w").unwrap();

        // 4. Poisoned audit bundle (0-byte analytics.mil) -> removed in default pass.
        let empty_mil = make_bundle(&root, "h_empty_mil", "b4.bundle", "H14G.bundle");
        fs::create_dir_all(empty_mil.join("weights")).unwrap();
        fs::write(empty_mil.join("weights/weights.bin"), b"w").unwrap();
        fs::write(empty_mil.join("analytics.mil"), b"").unwrap();

        // 5. Empty-weights audit bundle (empty weights/ + valid analytics.mil) -> only removed when include_empty_weights=true.
        let empty_weights = make_bundle(&root, "h_empty_weights", "b5.bundle", "H13G.bundle");
        fs::create_dir_all(empty_weights.join("weights")).unwrap();
        fs::write(empty_weights.join("analytics.mil"), b"mil").unwrap();

        let removed_first = prune_poisoned_e5rt_audit_bundles_in_dir(&root, false);
        assert_eq!(removed_first, 2);
        assert!(normal.is_dir());
        assert!(healthy.is_dir());
        assert!(!missing_mil.parent().unwrap().exists());
        assert!(!missing_mil.parent().unwrap().parent().unwrap().exists());
        assert!(!empty_mil.parent().unwrap().exists());
        assert!(empty_weights.is_dir());

        let removed_second = prune_poisoned_e5rt_audit_bundles_in_dir(&root, true);
        assert_eq!(removed_second, 1);
        assert!(normal.is_dir());
        assert!(healthy.is_dir());
        assert!(!empty_weights.parent().unwrap().exists());

        let _ = fs::remove_dir_all(&root);
    }
}
