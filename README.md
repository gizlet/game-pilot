# game-pilot

Dual-brain AI game player and headless 60fps capture agent for [Gizlet OS](https://gizlet.io) and web games.

`game-pilot` lets AI agents genuinely play games in the background without stealing foreground focus, record crisp 60fps video + exclusive audio + millisecond-accurate gamepad telemetry (`inputs.jsonl`), and export playtest journals (`journal.md`) and highlight timestamps (`highlights.jsonl`) for automated QA or video production.

## Architecture

```text
Game Backend (100% background, zero focus stealing)
  ├── GizletBridgeBackend   HTTP/WS client for gizlet/macos GizletBridge v0.16.16+ (Bearer auth, 24B WS envelope)
  ├── GzfrHeadlessBackend   Direct gizlet-game-host runner (GZVI v1 136B + GZFR v1 32B RGBA)
  └── WebPlayerBackend      Headless Chromium / Playwright + CDP screencast MP4 for gizlet.io/play/...
          │
          ├──▶ 0.5 ms Visual Sentinel (NumPy stuck & scene-change detector)
          ├──▶ System-1 Local Reflex (Fixed Qwen3.5-4B-MLX-4bit, single-forward logit scoring)
          └──▶ System-2 Strategist (Pluggable local CLI: agy | codex | claude | gemini | custom)
          │
          ▼
Session Outputs (./runs/<name>/)
  ├── bridge_capture/       GizletBridge 60fps H.264/HEVC video.mp4 + host-clock inputs.jsonl + recording.json
  ├── raw_capture.mp4       WebPlayer CDP screencast / headless FFmpeg H.264 MP4 capture
  ├── inputs.jsonl          Session logical gamepad telemetry
  ├── highlights.jsonl      Timestamped highlight markers (`game-pilot export-clips` slices MP4s)
  ├── journal.md            First-person playtest notes for commentary/scripts
  ├── contact_sheet.jpg     Visual summary grid of the run
  └── meta.json / trace.jsonl
```

### Why `Qwen3.5-4B-MLX-4bit` as the Fixed Local Reflex?

Benchmarked head-to-head on Apple M6 (24 GB) across 12 real Gizlet game frames (*Elements*, *Fishon*, *Dungeon Six*), a 24-item position-debiased permutation suite, a 10-case 8-way gamepad shootout, and a live 1.0x real-time *Sunskip Tennis* match:

| Candidate (Apple M6 · MLX 4-bit) | Disk / Peak RAM | Median Latency | 24-Item Debiased Acc | Slot Distribution (ideal 6,6,6,6) | Notes |
| --- | --- | ---: | ---: | :---: | --- |
| **`Qwen3.5-4B-MLX-4bit`** (`448×336`) | **2.85 GB / 3.44 GB** | **257 ms** (`211 ms` @ `320×240`) | **22/24 (91.7%)** | **`[6, 6, 6, 6]`** | Zero bias, zero backwards moves in 8-way play; fits even 16 GB Macs |
| `Gemma-4-E4B-it-4bit` (`soft_tokens=140`) | 4.82 GB / 5.25 GB | 257–270 ms | 23/24 (95.8%) | `[5, 7, 6, 6]` | Strong runner-up, +55% memory footprint |
| `Jev-Omni-MLX-4bit` (`12B`, `140 tokens`) | 6.37 GB / 6.77 GB | 424 ms | 18/24 (75.0%) | `[12, 4, 4, 4]` | Heavy slot-1 bias, slowest |
| `Qwen3.5-2B-4bit` (`448×336`) | 1.63 GB / 2.09 GB | 155 ms | 7/12 (58.3%) | — | Too weak on spatial navigation |

Rather than maintaining multiple fragile reflex engines, `game-pilot` locks in **single-forward logit scoring on `Qwen3.5-4B-MLX-4bit`**: one prefill pass reads exact option-digit logits with zero autoregressive generation and zero JSON syntax errors.

## Quick Start

```bash
# 1. Core install (Python 3.11+ with uv)
uv venv --python 3.12
uv pip install -e ".[mlx,web,dev]"

# 2. Check which System-2 local CLIs are installed on your machine
uv run game-pilot check-clis

# 3. Play immediately against live Web/WASM games (no GizletBridge needed)
uv run game-pilot play -c configs/elements.web.yaml --brain none --duration 30

# 4. Play a native macOS or .wasm game in the background via GizletBridge (Topic #243)
uv run game-pilot play -c configs/elements.bridge.yaml --brain codex
uv run game-pilot play -c configs/sunskip-tennis.bridge.yaml --time-scale 0.4

# 5. Slice highlights into individual clips for editing
uv run game-pilot export-clips --run-dir ./runs/elements-bridge
```

## Pluggable System-2 Local CLI Strategists

Configure `brain.type` in YAML or pass `--brain`:

- `agy` — Antigravity CLI (`agy -p ...`)
- `codex` — OpenAI Codex CLI (`codex exec -i <filmstrip.jpg> -o <out.txt> -`)
- `claude` — Claude Code CLI (`claude -p --output-format text ...`)
- `gemini` — Gemini CLI (`gemini -p ...`)
- `local-mlx` — Built-in offline Apple Silicon strategist reusing `Qwen3.5-4B-MLX-4bit` (great for turn-based card/puzzle games like *Summit Table* Texas Hold'em with zero external CLI required)
- `custom` — Any local CLI via `command_template` with `{prompt_file}`, `{image_file}`, `{output_file}`, `{model}` placeholders
- `none` — Pure System-1 local reflex mode

## Wire Protocols Implemented

- **`GZVI` v1 (`src/game_pilot/protocols/gzvi.py`)**: Exact 136-byte little-endian seqlock virtual gamepad file matching `gizlet/device-input` v2.4.0 (`GIZLET_VIRTUAL_INPUT`).
- **`GZFR` v1 (`src/game_pilot/protocols/gzfr.py`)**: Exact 32-byte little-endian header + raw RGBA8 frame stream matching `gizlet/skill` `gizlet-game-host` (`GIZLET_HEADLESS=1`).
- **`GizletBridge` (`src/game_pilot/backends/gizlet_bridge.py`)**: Full HTTP/WS client for `gizlet/macos` (`v0.16.16+`) with automatic Bearer token loading (`--token`, `GIZLET_BRIDGE_TOKEN`, or `bridge.token`), Unix-socket or `127.0.0.1:17777` loopback transport, 24-byte LE WebSocket binary frame envelope decoding, background launch (`headless` or `ScreenCaptureKit`), exclusive audio 60fps capture (`output_dir`), and logical gamepad injection.

## Development

```bash
uv run ruff check src tests
uv run pytest -v
```

## License

MIT
