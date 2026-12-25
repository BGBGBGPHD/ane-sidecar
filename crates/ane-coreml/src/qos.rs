//! macOS thread QoS class control and `NSProcessInfo` thermal state helpers.

use std::fmt;
use std::str::FromStr;

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Thread Quality-of-Service scheduling class for background inference workers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QosClass {
    #[default]
    Default,
    Utility,
    Background,
}

impl QosClass {
    /// Compact integer tag for lock-free atomic storage.
    pub fn as_u8(self) -> u8 {
        match self {
            QosClass::Default => 0,
            QosClass::Utility => 1,
            QosClass::Background => 2,
        }
    }

    /// Recover [`QosClass`] from its atomic tag.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => QosClass::Utility,
            2 => QosClass::Background,
            _ => QosClass::Default,
        }
    }

    #[cfg(target_os = "macos")]
    fn as_darwin_qos(self) -> u32 {
        match self {
            QosClass::Default => 0x15,    // QOS_CLASS_DEFAULT
            QosClass::Utility => 0x11,    // QOS_CLASS_UTILITY
            QosClass::Background => 0x09, // QOS_CLASS_BACKGROUND
        }
    }
}

impl fmt::Display for QosClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QosClass::Default => f.write_str("default"),
            QosClass::Utility => f.write_str("utility"),
            QosClass::Background => f.write_str("background"),
        }
    }
}

impl FromStr for QosClass {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "default" | "normal" => Ok(QosClass::Default),
            "utility" | "low" => Ok(QosClass::Utility),
            "background" | "bg" => Ok(QosClass::Background),
            other => {
                bail!("invalid QoS class '{other}' (expected default, utility, or background)")
            }
        }
    }
}

/// System thermal pressure level reported by `NSProcessInfo.processInfo.thermalState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThermalState {
    #[default]
    Nominal,
    Fair,
    Serious,
    Critical,
}

impl ThermalState {
    /// Compact integer tag for lock-free atomic storage.
    pub fn as_u8(self) -> u8 {
        match self {
            ThermalState::Nominal => 0,
            ThermalState::Fair => 1,
            ThermalState::Serious => 2,
            ThermalState::Critical => 3,
        }
    }

    /// Recover [`ThermalState`] from its atomic tag.
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => ThermalState::Fair,
            2 => ThermalState::Serious,
            3 => ThermalState::Critical,
            _ => ThermalState::Nominal,
        }
    }
}

impl fmt::Display for ThermalState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ThermalState::Nominal => f.write_str("nominal"),
            ThermalState::Fair => f.write_str("fair"),
            ThermalState::Serious => f.write_str("serious"),
            ThermalState::Critical => f.write_str("critical"),
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_self() -> *mut std::ffi::c_void;
    fn pthread_get_qos_class_np(
        thread: *mut std::ffi::c_void,
        qos_class: *mut u32,
        relative_priority: *mut i32,
    ) -> i32;
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

/// Read the calling thread's current raw Darwin `(qos_class, relative_priority)`.
#[cfg(target_os = "macos")]
fn get_current_darwin_qos() -> Option<(u32, i32)> {
    let mut qos_class: u32 = 0;
    let mut rel_prio: i32 = 0;
    let ret = unsafe { pthread_get_qos_class_np(pthread_self(), &mut qos_class, &mut rel_prio) };
    if ret == 0 {
        Some((qos_class, rel_prio))
    } else {
        None
    }
}

/// RAII guard that temporarily sets the calling thread's QoS class and restores the
/// previous `(qos_class, relative_priority)` on drop so pooled threads (such as Tokio's
/// blocking pool) are never permanently downgraded.
pub struct ScopedThreadQos {
    #[cfg(target_os = "macos")]
    restore: Option<(u32, i32)>,
}

impl ScopedThreadQos {
    /// Enter `target` QoS for the lifetime of the returned guard.
    pub fn enter(target: QosClass) -> Self {
        #[cfg(target_os = "macos")]
        {
            if target == QosClass::Default {
                return Self { restore: None };
            }
            let prev = get_current_darwin_qos();
            let applied = set_current_thread_qos(target);
            Self {
                restore: if applied { prev } else { None },
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = target;
            Self {}
        }
    }
}

impl Drop for ScopedThreadQos {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some((qos_class, rel_prio)) = self.restore.take() {
            unsafe {
                let _ = pthread_set_qos_class_self_np(qos_class, rel_prio);
            }
        }
    }
}

/// Set the calling thread's scheduling QoS class via `pthread_set_qos_class_self_np`.
///
/// Returns `true` when the OS accepts the QoS transition.
pub fn set_current_thread_qos(qos: QosClass) -> bool {
    #[cfg(target_os = "macos")]
    {
        let ret = unsafe { pthread_set_qos_class_self_np(qos.as_darwin_qos(), 0) };
        ret == 0
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = qos;
        false
    }
}

/// Query the current macOS thermal pressure state via `NSProcessInfo.processInfo.thermalState`.
pub fn current_thermal_state() -> ThermalState {
    #[cfg(target_os = "macos")]
    {
        use objc2::msg_send;
        use objc2::runtime::AnyClass;
        use objc2_foundation::NSInteger;

        let Some(cls) = AnyClass::get(c"NSProcessInfo") else {
            return ThermalState::Nominal;
        };
        let info: *mut objc2::runtime::AnyObject = unsafe { msg_send![cls, processInfo] };
        if info.is_null() {
            return ThermalState::Nominal;
        }
        let raw: NSInteger = unsafe { msg_send![info, thermalState] };
        match raw {
            0 => ThermalState::Nominal,
            1 => ThermalState::Fair,
            2 => ThermalState::Serious,
            _ => ThermalState::Critical,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        ThermalState::Nominal
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qos_class_parsing_and_display() {
        assert_eq!("default".parse::<QosClass>().unwrap(), QosClass::Default);
        assert_eq!("utility".parse::<QosClass>().unwrap(), QosClass::Utility);
        assert_eq!(
            "background".parse::<QosClass>().unwrap(),
            QosClass::Background
        );
        assert_eq!(QosClass::Utility.to_string(), "utility");
        assert!("turbo".parse::<QosClass>().is_err());

        for q in [QosClass::Default, QosClass::Utility, QosClass::Background] {
            assert_eq!(QosClass::from_u8(q.as_u8()), q);
        }
        for t in [
            ThermalState::Nominal,
            ThermalState::Fair,
            ThermalState::Serious,
            ThermalState::Critical,
        ] {
            assert_eq!(ThermalState::from_u8(t.as_u8()), t);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn set_current_thread_qos_succeeds_on_macos() {
        let _guard = ScopedThreadQos::enter(QosClass::Utility);
        assert_eq!(
            get_current_darwin_qos().map(|(q, _)| q),
            Some(QosClass::Utility.as_darwin_qos())
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn scoped_thread_qos_sets_and_restores_original_class() {
        assert!(set_current_thread_qos(QosClass::Default));
        let before = get_current_darwin_qos().expect("get initial QoS");
        {
            let _guard = ScopedThreadQos::enter(QosClass::Utility);
            let during = get_current_darwin_qos().expect("get utility QoS");
            assert_eq!(during.0, QosClass::Utility.as_darwin_qos());
        }
        let after = get_current_darwin_qos().expect("get restored QoS");
        assert_eq!(after, before);
    }

    #[test]
    fn current_thermal_state_does_not_panic() {
        let state = current_thermal_state();
        assert!(state <= ThermalState::Critical);
    }
}
