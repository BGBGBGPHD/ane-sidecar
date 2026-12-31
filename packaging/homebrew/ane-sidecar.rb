class AneSidecar < Formula
  desc "Local retrieval, reranking, and cross-agent memory on Apple Neural Engine (0 GPU ops)"
  homepage "https://bgbgbgphd.github.io/ane-sidecar/"
  url "https://github.com/BGBGBGPHD/ane-sidecar/releases/download/v0.2.0/ane-sidecar-v0.2.0-aarch64-apple-darwin.tar.gz"
  version "0.2.0"
  sha256 "fc6a3093384ad922aa265aaf3cc85714871f06fa7ef0d91978fe1c59d8e573ec"
  license "MIT"

  depends_on :macos
  depends_on arch: :arm64

  def install
    bin.install "ane-sidecar"
    pkgshare.install "converter"
  end

  service do
    run [opt_bin/"ane-sidecar", "serve", "--host", "127.0.0.1", "--port", "8765"]
    keep_alive true
    process_type :background
    working_dir var
    log_path var/"log/ane-sidecar.log"
    error_log_path var/"log/ane-sidecar.log"
    environment_variables PATH: std_service_path_env
  end

  def caveats
    <<~EOS
      Quickstart (no Xcode, no Python at runtime):
        cd /path/to/your/project
        ane-sidecar up --open

      Chinese 4D retrieval stack:
        ane-sidecar up --zh --open

      Wire up your IDE and coding agents (Antigravity, WorkBuddy, Codex, VS Code, Claude Code, Cursor):
        ane-sidecar install-mcp --client all --workspace .
        ane-sidecar install-skill --client all
        ane-sidecar install-plugin --workspace .

      Manage the shared background daemon or monitor live GPU watts:
        ane-sidecar daemon status
        ane-sidecar top

      Or run via Homebrew services (serves http://127.0.0.1:8765/dashboard):
        brew services start ane-sidecar
    EOS
  end

  test do
    assert_match "ane-sidecar", shell_output("#{bin}/ane-sidecar --help")
    assert_match version.to_s, shell_output("#{bin}/ane-sidecar --version")
  end
end
