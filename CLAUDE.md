# CLAUDE.md

Guidance for Claude Code when working in this repository.

| Section | What it governs |
|---|---|
| [What this repo is](#what-this-repo-is) | Purpose, target board, current state |
| [Where documents live](#where-documents-live) | Which folder a new document belongs in |
| [How to write here](#how-to-write-here) | Length, plain language, comments |
| [Running](#running) | How to reach the board |
| [Invariants](#invariants) | What must not be broken |
| [Git SOP](#git-sop) | Branching, commits, remotes |

## What this repo is

Benchmarks for NVIDIA PeopleNet on a Jetson Nano. Code is written on the WSL box and run on the board. No spec exists: the code and measured results are ground truth.

| Item | Value |
|---|---|
| Board | Jetson Nano Developer Kit, 4 GB RAM, 59 GB SD |
| Software | L4T R32.7.6, CUDA 10.2, TensorRT 8.2.1, Docker 20.10 |
| SSH | `jetson_onenet_tailscale` (Tailscale `100.127.114.35`) or `jetson_onenet` (LAN `192.168.18.138`), user `aeyron_onenet` |
| Clone on board | `~/peopleNet-jetson`, `origin` = org repo over SSH |
| Current state | setup only; benchmark videos go in `~/peopleNet-jetson` on the board |

## Where documents live

Pick by **who reads it**, not by topic.

| Home | Who reads it | Tracked? |
|---|---|---|
| `docs/` | **whoever runs the benchmarks.** Setup, commands. | yes |
| `devdocs/` | **the owner only.** Results, decisions. Short, plain, skimmable. | yes |
| `.claude/` | machinery: agents, plans. | yes |
| `claudeWorkingDocs/` | **Claude.** Reports, long drafts, raw logs, anything over ~1,500 words. | **no — gitignored** |

`devdocs/` stays readable in under an hour; longer material goes to `claudeWorkingDocs/` with a one-line pointer.

## How to write here

- **One document per unit of work.** Never split a unit's story.
- **Budgets.** Unit doc ≤ 200 lines. Over budget → `claudeWorkingDocs/` plus a link.
- **Never cite a bare identifier.** Plain words first, reference second.
- **Icons carry state:** ✅ done · ⏳ in progress · ⬜ not started · 🔴 needs the owner · ✋ checkpoint.
- **Results are measured or say "not measured".** Every number names the model precision, input size, batch, power mode and clocks it was taken at.
- **Comments:** rare, one line, say what. Never why. A runnable file's first comment is its run command.

## Running

Edit on WSL, push the branch, pull and run on the board.

```bash
ssh jetson_onenet_tailscale
cd ~/peopleNet-jetson && git pull
```

## Invariants

- The board also hosts `~/onenet_v1` and `~/vessel_compliance`. Never reconfigure them. During a benchmark the owner may have the `vessel_compliance` stack paused with `docker compose stop` / `docker compose start` in its folder; always start it again afterwards.
- DeepStream 6.0.1 runs in Docker. Engines are built FP16; the Nano has no fast INT8.
- Changing the power mode (`nvpmodel`) or clocks (`jetson_clocks`) is the owner's call; record the mode with every result.
- Engines, models and videos are never committed; the `.gitignore` drops them.

## Git SOP

Branch per unit of work; `main` stays runnable. Never commit to `main`, push or merge unasked.

Commit message: one line, `area: what changed`, ≤ 72 chars. No type prefix, no body, no trailers. Example: `bench: added trtexec fp16 sweep`.

**Remotes:** personal plus org.

| Remote | Gets | How |
|---|---|---|
| `origin` (`saad-jameel/peopleNet-jetson`) | everything tracked | `git push origin <branch>` |
| `aeyron` (`aeyron-tech/jetson-peopleNet-benchmark`) | `README.md`, `LICENSE`, `.gitignore`, `docs/`, `scripts/`, `configs/`, `docker/` | `git org` only, to a branch; merged by pull request. Org default branch is `aey/chore/repo-layout` by owner decision; `main` also exists |

Never on `aeyron`: `CLAUDE.md`, `.claude/`, `devdocs/`, `claudeWorkingDocs/`. A new code or setup folder is added to `PATHS` in `.git/push_org.sh` in the same change. The Jetson clone has one remote, `origin` = `git@github.com:aeyron-tech/jetson-peopleNet-benchmark.git` (SSH), and pulls the org code only.

Commands in docs and replies are simple and one per line, for the owner's learning: no long pipes or chained one-liners.

Before every commit, check `git status` and `git diff --staged`.

## Repo hygiene

- **The `.gitignore` is an allowlist** — `*` first, then un-ignores. A new top-level file or folder is invisible to git until a line is added.
- **`claudeWorkingDocs/` is gitignored.** Nothing tracked may depend on a file in there.
