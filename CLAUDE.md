# CLAUDE.md

Notes for agents working in this repo. Everything here was learned by hitting it.

## Check `.agents/skills/` first

This repo ships its own skills. Read the relevant `SKILL.md` before doing any of
these by hand — they encode conventions you will not infer from the code:

| Skill | Use for |
| --- | --- |
| `release-bump` | Finalizing a release: changelog stamp, version bump, commit and tag |
| `draft-release-notes` | Writing the `[Unreleased]` changelog section |
| `add-tts-engine` | Adding a new TTS backend |
| `triage-prs` | Triaging incoming pull requests |

## Version management

**Never hand-edit version strings.** Eight files carry the version, and
`.bumpversion.cfg` already lists all of them. Use the tooling:

```bash
bumpversion --allow-dirty <patch|minor|major>
```

To ship a release, use the `release-bump` skill in `.agents/skills/` — it stamps
the changelog, runs `bumpversion`, and creates the commit and tag. There is also
`draft-release-notes` for the changelog itself. **Check `.agents/skills/` before
writing release or version logic by hand.**

If you do edit versions manually, `.bumpversion.cfg`'s `current_version` goes
stale and the next `bumpversion` run fails, because its search strings still
reference the old version. Editing a few files by hand and leaving the rest is
worse than not bumping at all.

### Why it matters beyond cosmetics

Four of the tracked files are consumed at runtime, in places that are easy to
miss because they surface in different parts of the UI:

| File | Drives |
| --- | --- |
| `tauri/src-tauri/tauri.conf.json` | Installer filenames, Windows uninstall registry entry, `app.config().version` in Rust |
| `tauri/src-tauri/Cargo.toml` | The exe's PE `FileVersion`/`ProductVersion`, and `@tauri-apps/api`'s `getVersion()` — the **Settings page** |
| `app/package.json` | Imported by `app/src/components/Sidebar.tsx` — the **sidebar footer** |
| `backend/__init__.py` | What the sidecar prints for `--version`, and the GitHub release tag for GPU backend downloads |

A partial bump therefore does not merely display the wrong number in one corner
— it silently disables GPU acceleration (see below).

### `backend/__init__.py` is load-bearing, not cosmetic

`main.rs` activates a downloaded CUDA/ROCm backend **only if** the binary's
`--version` output matches the Tauri app version exactly. The probe runs
`voicebox-server-cuda --version`, which prints `backend.__version__`. On
mismatch it logs:

```
CUDA binary version mismatch: binary=0.5.0, app=0.5.1. Falling back to CPU.
```

The app then reports "no GPU detected" with no visible error. If GPU support
disappears after a version change, this is why — check that the installed
backend's `--version` equals the app version.

### The download-tag coupling

`backend/services/cuda.py` and `rocm.py` build their download URL as
`{GITHUB_RELEASES_URL}/v{__version__}/...`, so `__version__` doubles as *which
GitHub release to fetch the GPU backend from*. Bumping it to a version that has
no published release makes the in-app GPU download 404.

Do **not** resolve this by leaving `__version__` behind to keep the URL valid —
that breaks activation (above). For unreleased builds, keep all four in sync and
build the GPU backend locally instead.

### MSI rejects pre-release versions

`bundle.targets` is `"all"`, so Windows builds an MSI as well as the NSIS
installer, and the WiX bundler rejects semver pre-release suffixes. `0.5.1-dev`
fails the bundle step; use plain `MAJOR.MINOR.PATCH`.

### Verifying a bump

`bumpversion` keeps the files in sync, but the GPU gate is a runtime check, so
confirm it there too — start the app and check:

```bash
curl http://127.0.0.1:17493/health
```

`backend_variant` should read `cuda`/`rocm` (not `cpu`) when a GPU backend is
installed, and the Settings page and sidebar footer should show the same number.

## Local GPU backend for dev builds

`just build-server-cuda` builds the backend and installs it to
`%APPDATA%\sh.voicebox.app\backends\cuda`, but it does **not** write
`cuda-libs.json`. Without that file `get_installed_cuda_libs_version()` returns
`None`, so `check_and_update_cuda_binary()` concludes the CUDA libs are missing
and re-downloads the released backend over the local build **on every start**.

Write it manually after installing:

```json
{ "version": "cu128-v1" }
```

The value must match `CUDA_LIBS_VERSION` in `backend/services/cuda.py`.

## Build gotchas

- **`backend/voicebox-server.spec` is generated.** `build_binary.py` rewrites it
  on every build, and building on Windows silently drops the MLX entries
  (`mlx`, `mlx_audio`, `mlx_lm`) because MLX isn't installed there. Committing
  that breaks Apple Silicon builds. Revert it before committing:
  `git checkout -- backend/voicebox-server.spec`

- **The venv's torch flavour decides what lands in the sidecar.** Building the
  shipping CPU sidecar while `cu128` torch is installed produces a multi-GB
  "CPU" binary. Swap back to CPU torch first. The CPU sidecar should be roughly
  500 MB — much larger means CUDA torch leaked in.

- **Don't rebuild installers to test app logic.** Dev mode never freezes the
  sidecar (`scripts/setup-dev-sidecar.js` writes a placeholder purely so Tauri's
  `externalBin` check compiles) and runs the backend from source. `just dev`
  gives uvicorn `--reload` plus Vite HMR; only Rust changes need a recompile.
  Reserve the full PyInstaller + bundle cycle for shipping.

## Platform-specific behaviour worth knowing

STT has two independent implementations. `MLXSTTBackend` (Apple Silicon)
delegates to `mlx_whisper.generate()`, which handles long-form audio
internally; `PyTorchSTTBackend` (Windows/Linux) drives Whisper directly and has
to handle the 30-second window itself. A bug in one does not reproduce on the
other — check which backend a report came from before trying to reproduce.
