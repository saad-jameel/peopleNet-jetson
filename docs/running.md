# Running the benchmarks

All commands run **on the Jetson**, from `~/peopleNet-jetson`.

## One-time setup

| Step | Command |
|---|---|
| Build the DeepStream image | `docker build -t pnb-ds:6.0.1 docker/` |
| Put videos here | `~/peopleNet-jetson/videos/` |
| Model | `models/peoplenet_v2.3.4_onnx/` (pruned PeopleNet, NGC `pruned_quantized_decrypted_v2.3.4`) |

The first PeopleNet run builds the FP16 engine (several minutes). Later runs reuse it.

## Before every benchmark

```bash
cd ~/vessel_compliance
docker compose stop
cd ~/peopleNet-jetson
```

After:

```bash
cd ~/vessel_compliance
docker compose start
```

## Pipeline A — PeopleNet + tracker

```bash
python3 scripts/bench.py peoplenet --source videos/clip.mp4 --output none --tracker iou
```

| Option | Values | Default |
|---|---|---|
| `--source` | a file under this folder, or `rtsp://...` | required |
| `--output` | `none` (headless) · `osd` (boxes drawn, not encoded) · `file` (`output.mp4` in the run folder) · `rtsp` (`rtsp://<jetson-ip>:8555/peoplenet`) | `none` |
| `--tracker` | `none` · `iou` · `nvdcf` | `iou` |
| `--interval` | frames skipped between inferences | `0` |
| `--width` `--height` | size frames are scaled to before inference | `1280` `720` |
| `--duration` | seconds; `0` = until the file ends | `0` |
| `--loop` | restart the file at its end (use with `--duration`) | off |
| `--realtime` | play a file at its own fps, like a camera | off (as fast as possible) |
| `--target-fps` | fps the watchdog expects | `20` |
| `--name` | label added to the run folder | `run` |

## Pipeline B — decode stress, no output

Fixed number of decoders:

```bash
python3 scripts/bench.py decode --source rtsp://CAMERA_URL --copies 4 --duration 60
```

Ramp, adding one decoder per step until one cannot hold 20 fps:

```bash
python3 scripts/bench.py decode --source rtsp://CAMERA_URL --ramp 1:16 --step-seconds 60
```

The camera is read **once**; the compressed stream is copied to N hardware decoders. A file works too (`--source videos/clip.mp4 --loop`).

## Test camera (no real camera needed)

```bash
scripts/test_camera.sh start videos/clip.mp4
```

Serves the file in a loop at `rtsp://127.0.0.1:8554/cam`. Stop it with `scripts/test_camera.sh stop`.

## Watchdog

Starts with every run. Limits are in `configs/watchdog.json`.

| Limit | Default |
|---|---|
| Temperature (CPU, GPU, board) | 85 °C |
| RAM | 90 % |
| Swap used | 500 MB |
| fps below half of `--target-fps` | 10 s in a row, after 20 s warm-up |

A breach holds for 2 samples, then the pipeline is stopped cleanly: end-of-stream is sent, files are closed, the container exits. The Jetson is never rebooted or shut down. Ctrl+C does the same clean stop.

## What each run leaves

Folder `runs/<date>_<time>_<mode>_<name>/`:

| File | Holds |
|---|---|
| `meta.json` | options, power mode, clocks, commit, other containers running |
| `pipeline.csv` | per second, per stream: frames, fps, latency p50/p95, persons, track IDs |
| `system.csv` | per second: RAM, swap, CPU, GPU, memory bus, decoder/encoder clock, temperatures |
| `pipeline.log` | console output |
| `stop_reason.txt` | only when the watchdog stopped the run |
| `summary.json` | averages and peaks, printed at the end |

Power draw needs root to read; it shows `not measured` otherwise.
