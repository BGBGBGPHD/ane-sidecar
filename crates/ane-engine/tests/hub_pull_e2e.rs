//! End-to-end tests for zero-Python `pull_model` over a real local HTTP server.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use ane_engine::{pull_model, ModelManifest, PullOptions};

struct TestTempDir(PathBuf);

impl TestTempDir {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "ane-sidecar-hub-e2e-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).expect("create test temp dir");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestTempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn build_bundle_tarball(
    root: &Path,
    bundle_name: &str,
    dim: usize,
    marker: &str,
) -> (PathBuf, String) {
    let stage = root.join(format!("src-{bundle_name}-{marker}"));
    let inner = stage.join(bundle_name);
    let pkg = inner.join("model.mlpackage");
    fs::create_dir_all(&pkg).expect("create stub mlpackage dir");

    let manifest_json = format!(
        r#"{{
            "name": "{bundle_name}",
            "hf_id": "test/{bundle_name}",
            "kind": "embedding",
            "pooling": "cls",
            "dim": {dim},
            "buckets": [64, 128],
            "max_length": 512,
            "normalize": true,
            "query_prefix": "{marker}",
            "model_file": "model.mlpackage",
            "tokenizer_file": "tokenizer.json",
            "compute_plan": null,
            "compat_mode": "macos14",
            "quantize": "fp16"
        }}"#
    );
    fs::write(inner.join("model_manifest.json"), manifest_json).expect("write manifest");
    fs::write(inner.join("tokenizer.json"), "{}").expect("write tokenizer stub");
    fs::write(
        pkg.join("Manifest.json"),
        format!(r#"{{"marker":"{marker}"}}"#),
    )
    .expect("write mlpackage stub");

    let tarball = root.join(format!("{bundle_name}-{marker}.tar.gz"));
    let status = Command::new("/usr/bin/tar")
        .args(["-czf"])
        .arg(&tarball)
        .args(["-C"])
        .arg(&stage)
        .arg(bundle_name)
        .status()
        .expect("run /usr/bin/tar");
    assert!(status.success(), "tarball creation failed");

    let output = Command::new("/usr/bin/shasum")
        .args(["-a", "256"])
        .arg(&tarball)
        .output()
        .expect("run /usr/bin/shasum");
    assert!(output.status.success(), "shasum failed");
    let sha = String::from_utf8_lossy(&output.stdout)
        .split_whitespace()
        .next()
        .expect("sha256 token")
        .to_ascii_lowercase();

    (tarball, sha)
}

struct LocalTarServer {
    url: String,
    hits: Arc<AtomicUsize>,
    payload: Arc<Mutex<Vec<u8>>>,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl LocalTarServer {
    fn start(initial_payload: Vec<u8>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind local tcp listener");
        listener
            .set_nonblocking(true)
            .expect("set listener nonblocking");
        let addr = listener.local_addr().expect("listener local addr");
        let hits = Arc::new(AtomicUsize::new(0));
        let payload = Arc::new(Mutex::new(initial_payload));
        let stop = Arc::new(AtomicBool::new(false));

        let hits_bg = Arc::clone(&hits);
        let payload_bg = Arc::clone(&payload);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                        let mut req_buf = [0u8; 4096];
                        let _ = stream.read(&mut req_buf);
                        hits_bg.fetch_add(1, Ordering::SeqCst);

                        let body = payload_bg.lock().unwrap().clone();
                        let header = format!(
                            "HTTP/1.1 200 OK\r\n\
                             Content-Type: application/gzip\r\n\
                             Content-Length: {}\r\n\
                             Connection: close\r\n\r\n",
                            body.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(&body);
                        let _ = stream.flush();
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Self {
            url: format!("http://{addr}/bundle.tar.gz"),
            hits,
            payload,
            stop,
            handle: Some(handle),
        }
    }

    fn set_payload(&self, bytes: Vec<u8>) {
        *self.payload.lock().unwrap() = bytes;
    }

    fn hit_count(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }
}

impl Drop for LocalTarServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn has_temp_pull_dirs(models_dir: &Path) -> bool {
    let Ok(entries) = fs::read_dir(models_dir) else {
        return false;
    };
    entries
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".pull-"))
}

#[test]
fn pull_model_e2e_verify_skip_reject_and_force_overwrite() {
    let tmp = TestTempDir::new("main");
    let models_dir = tmp.path().join("models");
    let model_name = "test-embed";

    let (v1_tar, v1_sha) = build_bundle_tarball(tmp.path(), model_name, 384, "v1");
    let (v2_tar, v2_sha) = build_bundle_tarball(tmp.path(), model_name, 512, "v2");

    let server = LocalTarServer::start(fs::read(&v1_tar).expect("read v1 tar"));

    // 1. Fresh download with wrong SHA256 must fail and leave no target dir or temp dir.
    let bad_sha = "0".repeat(64);
    let err = pull_model(&PullOptions {
        model: model_name.to_string(),
        url: Some(server.url.clone()),
        repo: None,
        expected_sha256: Some(bad_sha.clone()),
        models_dir: Some(models_dir.clone()),
        force: false,
        allow_unverified: false,
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("SHA256 checksum mismatch"),
        "unexpected error: {err}"
    );
    assert!(!models_dir.join(model_name).exists());
    assert!(!has_temp_pull_dirs(&models_dir));
    assert_eq!(server.hit_count(), 1);

    // 2. Successful download + SHA256 verify + extract + manifest validation.
    let installed_dir = pull_model(&PullOptions {
        model: model_name.to_string(),
        url: Some(server.url.clone()),
        repo: None,
        expected_sha256: Some(v1_sha.clone()),
        models_dir: Some(models_dir.clone()),
        force: false,
        allow_unverified: false,
    })
    .expect("v1 pull should succeed");

    assert_eq!(installed_dir, models_dir.join(model_name));
    assert!(installed_dir.join("model.mlpackage").is_dir());
    assert!(installed_dir.join("tokenizer.json").is_file());
    let m1 = ModelManifest::load_from_dir(&installed_dir).expect("load v1 manifest");
    assert_eq!(m1.name, model_name);
    assert_eq!(m1.dim, 384);
    assert_eq!(m1.query_prefix.as_deref(), Some("v1"));
    assert_eq!(m1.compat_mode.as_deref(), Some("macos14"));
    assert_eq!(m1.quantize.as_deref(), Some("fp16"));
    assert!(!has_temp_pull_dirs(&models_dir));
    assert_eq!(server.hit_count(), 2);

    // 3. Existing model is skipped cleanly when force == false (no HTTP hit).
    let skipped_dir = pull_model(&PullOptions {
        model: model_name.to_string(),
        url: Some(server.url.clone()),
        repo: None,
        expected_sha256: Some(v1_sha),
        models_dir: Some(models_dir.clone()),
        force: false,
        allow_unverified: false,
    })
    .expect("skip pull should succeed");
    assert_eq!(skipped_dir, installed_dir);
    assert_eq!(server.hit_count(), 2);

    // 4. force == true with wrong SHA256 must NOT corrupt the existing installed model.
    server.set_payload(fs::read(&v2_tar).expect("read v2 tar"));
    let err = pull_model(&PullOptions {
        model: model_name.to_string(),
        url: Some(server.url.clone()),
        repo: None,
        expected_sha256: Some(bad_sha),
        models_dir: Some(models_dir.clone()),
        force: true,
        allow_unverified: false,
    })
    .unwrap_err();
    assert!(err.to_string().contains("SHA256 checksum mismatch"));
    let still_v1 = ModelManifest::load_from_dir(&installed_dir).expect("v1 must remain intact");
    assert_eq!(still_v1.dim, 384);
    assert_eq!(still_v1.query_prefix.as_deref(), Some("v1"));
    assert!(!has_temp_pull_dirs(&models_dir));
    assert_eq!(server.hit_count(), 3);

    // 5. force == true with matching SHA256 atomically overwrites with v2.
    let overwritten_dir = pull_model(&PullOptions {
        model: model_name.to_string(),
        url: Some(server.url.clone()),
        repo: None,
        expected_sha256: Some(v2_sha),
        models_dir: Some(models_dir.clone()),
        force: true,
        allow_unverified: false,
    })
    .expect("v2 force pull should succeed");
    assert_eq!(overwritten_dir, installed_dir);
    let m2 = ModelManifest::load_from_dir(&overwritten_dir).expect("load v2 manifest");
    assert_eq!(m2.dim, 512);
    assert_eq!(m2.query_prefix.as_deref(), Some("v2"));
    assert!(!has_temp_pull_dirs(&models_dir));
    assert_eq!(server.hit_count(), 4);
}
