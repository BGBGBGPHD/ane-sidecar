//! Zero-sudo Apple Silicon GPU power monitoring via `libIOReport.dylib`.
//!
//! Dynamically loads `/usr/lib/libIOReport.dylib` at runtime with no extra crate
//! dependencies and no root privileges required. If `libIOReport.dylib`, expected symbols,
//! or the `"Energy Model"` channel group are unavailable, [`PowerSampler::new`] returns
//! `None`. Note: `dlsym` verifies symbol presence only, not undocumented C ABI signature
//! compatibility across future macOS versions; set `ANE_SIDECAR_DISABLE_IOREPORT=1` to
//! bypass at runtime, or compile with `--no-default-features` to exclude this code path.

use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Environment variable disabling runtime `libIOReport.dylib` loading (`1`/`true`/`yes`).
pub const DISABLE_IOREPORT_ENV: &str = "ANE_SIDECAR_DISABLE_IOREPORT";

#[cfg(any(feature = "ioreport", test))]
fn is_ioreport_disabled_value(val: &str) -> bool {
    matches!(
        val.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    )
}

/// Delta power measurement captured by [`PowerSampler`].
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PowerSnapshot {
    pub gpu_power_watts: Option<f64>,
    pub elapsed_secs: f64,
}

#[cfg(not(feature = "ioreport"))]
mod stub {
    use super::*;

    /// No-op power sampler compiled when the `ioreport` feature is disabled.
    /// Guarantees zero `libIOReport.dylib` symbols or strings in the binary.
    pub struct PowerSampler;

    impl PowerSampler {
        pub fn new() -> Option<Self> {
            None
        }

        pub fn sample_delta(&mut self) -> PowerSnapshot {
            PowerSnapshot::default()
        }

        pub fn measure_gpu_power(_window: Duration) -> Option<f64> {
            None
        }
    }
}

#[cfg(not(feature = "ioreport"))]
pub use stub::PowerSampler;

#[cfg(feature = "ioreport")]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr;
    use std::time::Instant;

    const RTLD_LAZY: i32 = 0x1;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFDictionaryRef = *const c_void;
    type CFMutableDictionaryRef = *mut c_void;
    type CFArrayRef = *const c_void;
    type CFAllocatorRef = *const c_void;
    type IOReportSubscriptionRef = *const c_void;

    type CopyChannelsInGroupFn =
        unsafe extern "C" fn(CFStringRef, CFStringRef, u64, u64, u64) -> CFDictionaryRef;
    type CreateSubscriptionFn = unsafe extern "C" fn(
        *mut c_void,
        CFMutableDictionaryRef,
        *mut CFMutableDictionaryRef,
        u64,
        CFTypeRef,
    ) -> IOReportSubscriptionRef;
    type CreateSamplesFn = unsafe extern "C" fn(
        IOReportSubscriptionRef,
        CFMutableDictionaryRef,
        CFTypeRef,
    ) -> CFDictionaryRef;
    type CreateSamplesDeltaFn =
        unsafe extern "C" fn(CFDictionaryRef, CFDictionaryRef, CFTypeRef) -> CFDictionaryRef;
    type ChannelGetStringFn = unsafe extern "C" fn(CFDictionaryRef) -> CFStringRef;
    type SimpleGetIntegerValueFn = unsafe extern "C" fn(CFDictionaryRef, i32) -> i64;

    extern "C" {
        fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFStringCreateWithCString(
            alloc: CFAllocatorRef,
            c_str: *const c_char,
            encoding: u32,
        ) -> CFStringRef;
        fn CFStringGetCString(
            the_string: CFStringRef,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFDictionaryCreateMutableCopy(
            allocator: CFAllocatorRef,
            capacity: isize,
            the_dict: CFDictionaryRef,
        ) -> CFMutableDictionaryRef;
        fn CFDictionaryGetValue(the_dict: CFDictionaryRef, key: *const c_void) -> *const c_void;
        fn CFArrayGetCount(the_array: CFArrayRef) -> isize;
        fn CFArrayGetValueAtIndex(the_array: CFArrayRef, idx: isize) -> *const c_void;
        fn CFRelease(cf: CFTypeRef);
    }

    struct IOReportFns {
        copy_channels_in_group: CopyChannelsInGroupFn,
        create_subscription: CreateSubscriptionFn,
        create_samples: CreateSamplesFn,
        create_samples_delta: CreateSamplesDeltaFn,
        channel_get_channel_name: ChannelGetStringFn,
        channel_get_unit_label: ChannelGetStringFn,
        simple_get_integer_value: SimpleGetIntegerValueFn,
    }

    unsafe fn lookup_symbol(lib: *mut c_void, name: &CStr) -> Option<*mut c_void> {
        let ptr = dlsym(lib, name.as_ptr());
        if ptr.is_null() {
            None
        } else {
            Some(ptr)
        }
    }

    impl IOReportFns {
        /// Resolve all required `libIOReport.dylib` entry points.
        ///
        /// # Safety
        /// `dlsym` validates symbol names only — not C ABI signatures. Calling these pointers
        /// relies on Apple preserving the existing `IOReport` C ABI on macOS.
        unsafe fn load(lib: *mut c_void) -> Option<Self> {
            Some(Self {
                copy_channels_in_group: std::mem::transmute::<*mut c_void, CopyChannelsInGroupFn>(
                    lookup_symbol(lib, c"IOReportCopyChannelsInGroup")?,
                ),
                create_subscription: std::mem::transmute::<*mut c_void, CreateSubscriptionFn>(
                    lookup_symbol(lib, c"IOReportCreateSubscription")?,
                ),
                create_samples: std::mem::transmute::<*mut c_void, CreateSamplesFn>(lookup_symbol(
                    lib,
                    c"IOReportCreateSamples",
                )?),
                create_samples_delta: std::mem::transmute::<*mut c_void, CreateSamplesDeltaFn>(
                    lookup_symbol(lib, c"IOReportCreateSamplesDelta")?,
                ),
                channel_get_channel_name: std::mem::transmute::<*mut c_void, ChannelGetStringFn>(
                    lookup_symbol(lib, c"IOReportChannelGetChannelName")?,
                ),
                channel_get_unit_label: std::mem::transmute::<*mut c_void, ChannelGetStringFn>(
                    lookup_symbol(lib, c"IOReportChannelGetUnitLabel")?,
                ),
                simple_get_integer_value: std::mem::transmute::<*mut c_void, SimpleGetIntegerValueFn>(
                    lookup_symbol(lib, c"IOReportSimpleGetIntegerValue")?,
                ),
            })
        }
    }

    /// Owned wrapper around a CoreFoundation string created via `CFStringCreateWithCString`.
    struct OwnedCFString(CFStringRef);

    impl OwnedCFString {
        fn new(s: &str) -> Option<Self> {
            let c_str = CString::new(s).ok()?;
            let cf = unsafe {
                CFStringCreateWithCString(ptr::null(), c_str.as_ptr(), K_CF_STRING_ENCODING_UTF8)
            };
            if cf.is_null() {
                None
            } else {
                Some(Self(cf))
            }
        }

        fn as_ref(&self) -> CFStringRef {
            self.0
        }
    }

    impl Drop for OwnedCFString {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { CFRelease(self.0) };
            }
        }
    }

    fn cf_string_to_rust(cf: CFStringRef) -> Option<String> {
        if cf.is_null() {
            return None;
        }
        let mut buf = [0u8; 256];
        let ok = unsafe {
            CFStringGetCString(
                cf,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        if !ok {
            return None;
        }
        let c_str = unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) };
        c_str.to_str().ok().map(|s| s.to_string())
    }

    /// Convert an energy reading and its IOReport unit label to joules.
    fn energy_to_joules(raw_value: i64, unit_label: &str) -> Option<f64> {
        if raw_value < 0 {
            return None;
        }
        let v = raw_value as f64;
        let scale = match unit_label.trim() {
            "nJ" => 1e-9,
            "uJ" | "µJ" | "μJ" => 1e-6,
            "mJ" => 1e-3,
            "J" => 1.0,
            _ => return None,
        };
        Some(v * scale)
    }

    /// Stateful `IOReport` energy sampler targeting the Apple Silicon `"Energy Model"` group.
    pub struct PowerSampler {
        lib_handle: *mut c_void,
        fns: IOReportFns,
        subscription: IOReportSubscriptionRef,
        subbed_channels: CFMutableDictionaryRef,
        channels_key: CFStringRef,
        prev_sample: CFDictionaryRef,
        prev_time: Instant,
    }

    // SAFETY: All raw CoreFoundation and `dlopen` handles are exclusively owned by this
    // `PowerSampler`, accessed only through `&mut self`, and cleanly released in `Drop`.
    unsafe impl Send for PowerSampler {}

    impl Drop for PowerSampler {
        fn drop(&mut self) {
            unsafe {
                if !self.prev_sample.is_null() {
                    CFRelease(self.prev_sample);
                    self.prev_sample = ptr::null();
                }
                if !self.channels_key.is_null() {
                    CFRelease(self.channels_key);
                    self.channels_key = ptr::null();
                }
                if !self.subbed_channels.is_null() {
                    CFRelease(self.subbed_channels as CFTypeRef);
                    self.subbed_channels = ptr::null_mut();
                }
                if !self.subscription.is_null() {
                    CFRelease(self.subscription);
                    self.subscription = ptr::null();
                }
                if !self.lib_handle.is_null() {
                    dlclose(self.lib_handle);
                    self.lib_handle = ptr::null_mut();
                }
            }
        }
    }

    impl PowerSampler {
        /// Open `libIOReport.dylib` and subscribe to the `"Energy Model"` channel group.
        ///
        /// Returns `None` if `ANE_SIDECAR_DISABLE_IOREPORT` is enabled, or if
        /// `libIOReport.dylib`, required symbols, or energy channels are unavailable.
        pub fn new() -> Option<Self> {
            if std::env::var(DISABLE_IOREPORT_ENV)
                .ok()
                .is_some_and(|v| is_ioreport_disabled_value(&v))
            {
                return None;
            }
            let lib_path = c"/usr/lib/libIOReport.dylib";
            let lib_handle = unsafe { dlopen(lib_path.as_ptr(), RTLD_LAZY) };
            if lib_handle.is_null() {
                return None;
            }

            let Some(fns) = (unsafe { IOReportFns::load(lib_handle) }) else {
                unsafe { dlclose(lib_handle) };
                return None;
            };

            let Some(group_name) = OwnedCFString::new("Energy Model") else {
                unsafe { dlclose(lib_handle) };
                return None;
            };

            let raw_channels =
                unsafe { (fns.copy_channels_in_group)(group_name.as_ref(), ptr::null(), 0, 0, 0) };
            if raw_channels.is_null() {
                unsafe { dlclose(lib_handle) };
                return None;
            }

            let mutable_channels =
                unsafe { CFDictionaryCreateMutableCopy(ptr::null(), 0, raw_channels) };
            unsafe { CFRelease(raw_channels) };
            if mutable_channels.is_null() {
                unsafe { dlclose(lib_handle) };
                return None;
            }

            let mut subbed_channels: CFMutableDictionaryRef = ptr::null_mut();
            let subscription = unsafe {
                (fns.create_subscription)(
                    ptr::null_mut(),
                    mutable_channels,
                    &mut subbed_channels,
                    0,
                    ptr::null(),
                )
            };
            unsafe { CFRelease(mutable_channels as CFTypeRef) };

            if subscription.is_null() || subbed_channels.is_null() {
                if !subbed_channels.is_null() {
                    unsafe { CFRelease(subbed_channels as CFTypeRef) };
                }
                if !subscription.is_null() {
                    unsafe { CFRelease(subscription) };
                }
                unsafe { dlclose(lib_handle) };
                return None;
            }

            let key_cstr = c"IOReportChannels";
            let channels_key = unsafe {
                CFStringCreateWithCString(ptr::null(), key_cstr.as_ptr(), K_CF_STRING_ENCODING_UTF8)
            };
            if channels_key.is_null() {
                unsafe {
                    CFRelease(subbed_channels as CFTypeRef);
                    CFRelease(subscription);
                    dlclose(lib_handle);
                }
                return None;
            }

            let prev_sample =
                unsafe { (fns.create_samples)(subscription, subbed_channels, ptr::null()) };
            if prev_sample.is_null() {
                unsafe {
                    CFRelease(channels_key);
                    CFRelease(subbed_channels as CFTypeRef);
                    CFRelease(subscription);
                    dlclose(lib_handle);
                }
                return None;
            }

            Some(Self {
                lib_handle,
                fns,
                subscription,
                subbed_channels,
                channels_key,
                prev_sample,
                prev_time: Instant::now(),
            })
        }

        /// Take a new sample, compute delta GPU power since the previous baseline, and
        /// advance the baseline sample to the new snapshot.
        pub fn sample_delta(&mut self) -> PowerSnapshot {
            let now = Instant::now();
            let elapsed_secs = now.duration_since(self.prev_time).as_secs_f64();

            let cur_sample = unsafe {
                (self.fns.create_samples)(self.subscription, self.subbed_channels, ptr::null())
            };
            if cur_sample.is_null() {
                return PowerSnapshot {
                    gpu_power_watts: None,
                    elapsed_secs,
                };
            }

            let delta = unsafe {
                (self.fns.create_samples_delta)(self.prev_sample, cur_sample, ptr::null())
            };

            let gpu_energy_joules = if !delta.is_null() {
                let energy = self.extract_gpu_energy_joules(delta);
                unsafe { CFRelease(delta) };
                energy
            } else {
                None
            };

            // Advance baseline: release old s1, retain s2 as the new baseline.
            unsafe { CFRelease(self.prev_sample) };
            self.prev_sample = cur_sample;
            self.prev_time = now;

            let gpu_power_watts = match gpu_energy_joules {
                Some(joules) if elapsed_secs > 0.0 => {
                    let watts = joules / elapsed_secs;
                    if watts.is_finite() && watts >= 0.0 {
                        Some(watts)
                    } else {
                        None
                    }
                }
                _ => None,
            };

            PowerSnapshot {
                gpu_power_watts,
                elapsed_secs,
            }
        }

        /// Convenience helper: sample average GPU power over `window`.
        pub fn measure_gpu_power(window: Duration) -> Option<f64> {
            let mut sampler = Self::new()?;
            if !window.is_zero() {
                std::thread::sleep(window);
            }
            sampler.sample_delta().gpu_power_watts
        }

        fn extract_gpu_energy_joules(&self, delta: CFDictionaryRef) -> Option<f64> {
            let channels_val = unsafe { CFDictionaryGetValue(delta, self.channels_key) };
            if channels_val.is_null() {
                return None;
            }
            let channels = channels_val as CFArrayRef;
            let count = unsafe { CFArrayGetCount(channels) };
            if count <= 0 {
                return None;
            }

            for idx in 0..count {
                let item = unsafe { CFArrayGetValueAtIndex(channels, idx) };
                if item.is_null() {
                    continue;
                }
                let name_cf = unsafe { (self.fns.channel_get_channel_name)(item) };
                let Some(name) = cf_string_to_rust(name_cf) else {
                    continue;
                };
                if name != "GPU Energy" {
                    continue;
                }
                let unit_cf = unsafe { (self.fns.channel_get_unit_label)(item) };
                let unit = cf_string_to_rust(unit_cf).unwrap_or_default();
                let raw = unsafe { (self.fns.simple_get_integer_value)(item, 0) };
                return energy_to_joules(raw, &unit);
            }

            None
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn unit_conversion_handles_energy_units() {
            assert!((energy_to_joules(1_000_000_000, "nJ").unwrap() - 1.0).abs() < 1e-12);
            assert!((energy_to_joules(1_000_000, "uJ").unwrap() - 1.0).abs() < 1e-12);
            assert!((energy_to_joules(1_000_000, "µJ").unwrap() - 1.0).abs() < 1e-12);
            assert!((energy_to_joules(1_000, "mJ").unwrap() - 1.0).abs() < 1e-12);
            assert!((energy_to_joules(1_000, " mJ ").unwrap() - 1.0).abs() < 1e-12);
            assert!(energy_to_joules(-1, "mJ").is_none());
            assert!(energy_to_joules(10, "W").is_none());
        }

        #[test]
        fn sampler_reports_finite_non_negative_gpu_power_on_apple_silicon() {
            let Some(mut sampler) = PowerSampler::new() else {
                eprintln!("skipping IOReport GPU power test: Energy Model unavailable (expected on CI VMs)");
                return;
            };
            std::thread::sleep(Duration::from_millis(150));
            let snap = sampler.sample_delta();
            assert!(
                snap.elapsed_secs >= 0.1,
                "elapsed_secs={}",
                snap.elapsed_secs
            );
            let Some(watts) = snap.gpu_power_watts else {
                eprintln!("skipping IOReport GPU power assertion: GPU Energy channel unavailable");
                return;
            };
            assert!(
                watts.is_finite() && watts >= 0.0,
                "unexpected watts={watts}"
            );
        }
    }
}

#[cfg(feature = "ioreport")]
pub use imp::PowerSampler;

#[cfg(test)]
mod env_tests {
    use super::*;

    #[test]
    fn ioreport_disable_env_parsing() {
        assert!(is_ioreport_disabled_value("1"));
        assert!(is_ioreport_disabled_value("true"));
        assert!(is_ioreport_disabled_value("TRUE"));
        assert!(is_ioreport_disabled_value(" yes "));
        assert!(!is_ioreport_disabled_value("0"));
        assert!(!is_ioreport_disabled_value("false"));
        assert!(!is_ioreport_disabled_value(""));
    }
}
