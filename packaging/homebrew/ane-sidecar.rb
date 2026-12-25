class AneSidecar < Formula
  desc "Zero-GPU Apple Neural Engine local sidecar for embeddings, reranking, OpenAI API, and MCP"
  homepage "https://github.com/BGBGBGPHD/ane-sidecar"
  url "https://github.com/BGBGBGPHD/ane-sidecar/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"
  license "MIT"
  head "https://github.com/BGBGBGPHD/ane-sidecar.git", branch: "main"

  depends_on :macos
  depends_on arch: :arm64
  depends_on "rust" => :build

  def install
    system "cargo", "install", *std_cargo_args(path: "crates/ane-cli")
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
      Convert starter CoreML ANE models (no Xcode required):
        uv venv #{pkgshare}/converter/.venv --python 3.12
        uv pip install --python #{pkgshare}/converter/.venv/bin/python -e #{pkgshare}/converter
        #{pkgshare}/converter/.venv/bin/python #{pkgshare}/converter/convert.py --model bge-small-en-v1.5
        #{pkgshare}/converter/.venv/bin/python #{pkgshare}/converter/convert.py --model ms-marco-minilm-l6

      Optional INT8 quantized embedding model:
        #{pkgshare}/converter/.venv/bin/python #{pkgshare}/converter/convert.py \\
          --model bge-small-en-v1.5 --quantize int8 --out-name bge-small-en-v1.5-int8

      Verify ANE placement and monitor live telemetry:
        ane-sidecar audit
        ane-sidecar top

      Run as a background daemon (serves http://127.0.0.1:8765/dashboard):
        brew services start ane-sidecar

      Or register as an MCP server in Claude Code:
        claude mcp add ane-sidecar -- ane-sidecar mcp --workspace .
    EOS
  end

  test do
    assert_match "ane-sidecar", shell_output("#{bin}/ane-sidecar --help")
    assert_match version.to_s, shell_output("#{bin}/ane-sidecar --version")
  end
end
