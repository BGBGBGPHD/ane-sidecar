# Changelog

## 0.2.0

- Marketplace and Open VSX packaging metadata (`icon.png`, `keywords`, `galleryBanner`, `repository.directory`, `LICENSE`).
- Multi-root workspace support via `getWorkspaceFolder(editor.document.uri)`.
- Lean status bar polling (skips redundant `ane/register_workspace` on each 15 s refresh).
- Dynamic loopback `dashboard_url` discovery from `ane_status`.

## 0.1.0

- Initial zero-dependency VS Code extension connecting directly to `~/.ane-sidecar/daemon.sock`.
