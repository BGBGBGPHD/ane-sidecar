use ane_coreml::{build_chip_profile, detect_chip_profile, ChipGeneration, ChipProfile, ChipTier};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn parses_all_apple_silicon_generations_and_tiers() {
    let cases = [
        (
            "Apple M1",
            8 * GIB,
            8,
            "15.1",
            ChipGeneration::M1,
            ChipTier::Base,
            8,
            11.0,
            2,
            4,
        ),
        (
            "Apple M1 Ultra",
            128 * GIB,
            20,
            "15.2",
            ChipGeneration::M1,
            ChipTier::Ultra,
            128,
            22.0,
            4,
            8,
        ),
        (
            "Apple M2 Pro",
            32 * GIB,
            12,
            "15.3",
            ChipGeneration::M2,
            ChipTier::Pro,
            32,
            15.8,
            3,
            8,
        ),
        (
            "Apple M2 Ultra",
            192 * GIB,
            24,
            "15.3",
            ChipGeneration::M2,
            ChipTier::Ultra,
            192,
            31.6,
            4,
            8,
        ),
        (
            "Apple M3 Max",
            64 * GIB,
            16,
            "15.4",
            ChipGeneration::M3,
            ChipTier::Max,
            64,
            18.0,
            4,
            8,
        ),
        (
            "Apple M3 Ultra",
            256 * GIB,
            32,
            "15.4",
            ChipGeneration::M3,
            ChipTier::Ultra,
            256,
            36.0,
            4,
            8,
        ),
        (
            "Apple M4",
            16 * GIB,
            10,
            "27.2",
            ChipGeneration::M4,
            ChipTier::Base,
            16,
            38.0,
            2,
            8,
        ),
        (
            "Apple M4 Max",
            64 * GIB,
            16,
            "15.5",
            ChipGeneration::M4,
            ChipTier::Max,
            64,
            38.0,
            4,
            8,
        ),
        (
            "Apple M4 Ultra",
            256 * GIB,
            32,
            "27.0",
            ChipGeneration::M4,
            ChipTier::Ultra,
            256,
            76.0,
            4,
            8,
        ),
        (
            "Apple M5",
            24 * GIB,
            12,
            "27.2",
            ChipGeneration::M5,
            ChipTier::Base,
            24,
            45.0,
            2,
            8,
        ),
        (
            "Apple M5 Ultra",
            256 * GIB,
            32,
            "27.2",
            ChipGeneration::M5,
            ChipTier::Ultra,
            256,
            90.0,
            4,
            8,
        ),
    ];

    for (
        name,
        mem_bytes,
        cores,
        macos,
        exp_gen,
        exp_tier,
        exp_mem_gb,
        exp_tops,
        exp_pool,
        exp_batch,
    ) in cases
    {
        let profile = build_chip_profile(name, mem_bytes, cores, macos);
        assert_eq!(profile.chip_name, name);
        assert_eq!(profile.generation, exp_gen, "chip={name}");
        assert_eq!(profile.tier, exp_tier, "chip={name}");
        assert_eq!(profile.memory_gb, exp_mem_gb, "chip={name}");
        assert_eq!(profile.cpu_cores, cores, "chip={name}");
        assert_eq!(profile.ane_tops_estimate, exp_tops, "chip={name}");
        assert_eq!(profile.recommended_pool_size, exp_pool, "chip={name}");
        assert_eq!(profile.recommended_batch_size, exp_batch, "chip={name}");
        assert!(
            (1..=8).contains(&profile.recommended_pool_size),
            "pool out of range for {name}"
        );
    }
}

#[test]
fn case_insensitive_chip_parsing() {
    let profile = build_chip_profile("  apple m4 max  ", 48 * GIB, 16, "15.0");
    assert_eq!(profile.chip_name, "apple m4 max");
    assert_eq!(profile.generation, ChipGeneration::M4);
    assert_eq!(profile.tier, ChipTier::Max);
    assert_eq!(profile.ane_tops_estimate, 38.0);
    assert_eq!(profile.recommended_pool_size, 4);
}

#[test]
fn multifunction_support_depends_on_macos_major() {
    let macos14 = build_chip_profile("Apple M4", 16 * GIB, 10, "14.7.2");
    assert_eq!(macos14.macos_major, 14);
    assert!(!macos14.supports_multifunction);

    let macos15 = build_chip_profile("Apple M4", 16 * GIB, 10, "15.0");
    assert_eq!(macos15.macos_major, 15);
    assert!(macos15.supports_multifunction);

    let macos27 = build_chip_profile("Apple M4", 16 * GIB, 10, "27.2");
    assert_eq!(macos27.macos_major, 27);
    assert!(macos27.supports_multifunction);

    let bad_ver = build_chip_profile("Apple M4", 16 * GIB, 10, "invalid");
    assert_eq!(bad_ver.macos_major, 0);
    assert!(!bad_ver.supports_multifunction);
}

#[test]
fn batch_size_adapts_for_8gb_m1_vs_16gb_m4() {
    let m1_8gb = build_chip_profile("Apple M1", 8 * GIB, 8, "15.0");
    assert_eq!(m1_8gb.recommended_batch_size, 4);

    let m1_16gb = build_chip_profile("Apple M1", 16 * GIB, 8, "15.0");
    assert_eq!(m1_16gb.recommended_batch_size, 8);

    let m4_16gb = build_chip_profile("Apple M4", 16 * GIB, 10, "27.2");
    assert_eq!(m4_16gb.recommended_batch_size, 8);
}

#[test]
fn unknown_chip_falls_back_gracefully() {
    let unknown = build_chip_profile("Intel(R) Core(TM) i9-9980HK", 32 * GIB, 16, "");
    assert_eq!(unknown.generation, ChipGeneration::Unknown);
    assert_eq!(unknown.tier, ChipTier::Unknown);
    assert_eq!(unknown.macos_major, 0);
    assert!(!unknown.supports_multifunction);
    assert_eq!(unknown.ane_tops_estimate, 0.0);
    assert_eq!(unknown.recommended_pool_size, 2);
    assert_eq!(unknown.recommended_batch_size, 8);
}

#[test]
fn chip_profile_serde_roundtrip() {
    let original = build_chip_profile("Apple M4 Max", 64 * GIB, 16, "27.2");
    let json = serde_json::to_string(&original).expect("serialize ChipProfile");
    let decoded: ChipProfile = serde_json::from_str(&json).expect("deserialize ChipProfile");
    assert_eq!(decoded, original);
}

#[test]
fn live_detect_host_profile() {
    let profile = detect_chip_profile();
    let again = detect_chip_profile();
    assert!(std::ptr::eq(profile, again), "profile should be cached");

    assert!(!profile.chip_name.is_empty());
    assert!(profile.memory_gb > 0);
    assert!(profile.recommended_pool_size >= 1);
    assert!(profile.recommended_batch_size >= 1);

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        assert_ne!(
            profile.generation,
            ChipGeneration::Unknown,
            "expected Apple Silicon chip, got {profile:?}"
        );
        assert!(profile.ane_tops_estimate > 0.0);
        assert!(profile.macos_major >= 14);
        assert_eq!(profile.supports_multifunction, profile.macos_major >= 15);
    }
}
