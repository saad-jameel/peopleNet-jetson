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
| `--source` | a file under this folder, or `rtsp://...`; repeat it (or a comma list) for several streams | required |
| `--stagger` | seconds between adding each next source to the running pipeline | `0` |
| `--output` | `none` (headless) · `osd` (boxes drawn, not encoded) · `file` (`output.mp4` in the run folder) · `rtsp` (`rtsp://<jetson-ip>:8555/peoplenet`) | `none` |
| `--tracker` | `none` · `iou` · `nvdcf` · `bytetrack` (Python ByteTrack, uses `configs/peoplenet_pgie_bytetrack.txt`) | `iou` |
| `--no-model` | decode and `nvstreammux` only: no nvinfer, no tracker; overlay shows Input/Output FPS; model and tracker columns stay empty | off |
| `--pgie` | nvinfer config file | `configs/peoplenet_pgie.txt`; with `bytetrack`: `configs/peoplenet_pgie_bytetrack.txt` |
| `--interval` | frames skipped between inferences | `0` |
| `--width` `--height` | size frames are scaled to before inference | `1280` `720` |
| `--duration` | seconds; `0` = until the file ends | `0` |
| `--loop` | restart the file at its end (use with `--duration`) | off |
| `--realtime` | play a file at its own fps, like a camera | off (as fast as possible) |
| `--target-fps` | fps the watchdog expects; `0` turns the fps rule off | `20` |
| `--name` | label added to the run folder | `run` |

With `--output osd`, `file` or `rtsp`, every frame shows Input FPS, Output FPS and the number of people; with a tracker each box shows its track ID.

Model only, saved to a file, 2 minutes:

```bash
python3 scripts/bench.py peoplenet --source videos/clip.mp4 --output file --tracker none --duration 120 --target-fps 0 --name modelOnly
```

Same with ByteTrack:

```bash
python3 scripts/bench.py peoplenet --source videos/clip.mp4 --output file --tracker bytetrack --duration 120 --target-fps 0 --name modelTracker
```

## Several cameras

Three cameras, one added every 30 s, 2 minutes, grid video saved:

```bash
python3 scripts/bench.py peoplenet --source rtsp://CAM1 --source rtsp://CAM2 --source rtsp://CAM3 --stagger 30 --output file --tracker bytetrack --duration 120 --target-fps 0 --name modelTracker
```

| With N sources | What happens |
|---|---|
| `nvstreammux` | batch size N, live source on for `rtsp://`, sends a part batch after `--mux-timeout-us` (default 10000 = 10 ms) |
| `nvinfer` | batch size N, engine `peoplenet_fp16_bN.engine` (name taken from the pgie config, `_b1` becomes `_bN`) |
| ByteTrack | one tracker per stream |
| `--output` not `none` | `nvmultistreamtiler` makes one grid (2x2 for 3 or 4 sources) at `--width` x `--height`; each tile shows Input FPS, Output FPS, People |
| CSV | one row per stream per second (`stream` = 0, 1, 2); `model_ms` is per batch |
| `summary.json` | `phases`: averages while 1, 2, 3 ... sources are added |

Build the batch-3 engine once before the first 3-stream run (about 10 minutes):

```bash
cd models/peoplenet_v2.3.4_onnx
/usr/src/tensorrt/bin/trtexec --onnx=resnet34_peoplenet_int8.onnx --fp16 --workspace=512 --minShapes=input_1:0:1x3x544x960 --optShapes=input_1:0:3x3x544x960 --maxShapes=input_1:0:3x3x544x960 --saveEngine=peoplenet_fp16_b3.engine
cd ~/peopleNet-jetson
```

ByteTrack settings: track threshold 0.5, match threshold 0.8, 30-frame buffer. Its config lowers the person threshold to 0.1 so low-score boxes reach the tracker; boxes not matched to a track are removed before drawing.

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
| Swap growth since the run started | 500 MB |
| fps below half of `--target-fps` | 10 s in a row, after 20 s warm-up |

A breach holds for 2 samples, then the pipeline is stopped cleanly: end-of-stream is sent, files are closed, the container exits. The Jetson is never rebooted or shut down. Ctrl+C does the same clean stop.

## What each run leaves

Folder `runs/<date>_<time>_<mode>_<name>/`:

| File | Holds |
|---|---|
| `meta.json` | options, power mode, clocks, commit, other containers running |
| `pipeline.csv` | one row per second (columns below); decode runs: frames, fps, latency, per stream |
| `pipeline_10s.csv` | PeopleNet runs: same columns, one row per 10 s |
| `system.csv` | per second: RAM, swap, CPU, GPU, memory bus, decoder/encoder clock, temperatures |
| `pipeline.log` | console output |
| `stop_reason.txt` | only when the watchdog stopped the run |
| `summary.json` | averages and peaks, printed at the end |

Power draw needs root to read; it shows `not measured` otherwise.

PeopleNet `pipeline.csv` columns:

| Column | Meaning |
|---|---|
| `t_s` | seconds since the run started (same clock as `system.csv`) |
| `stream` | source number, `0` = first `--source` |
| `frames` | frames out of inference (and tracker) in the window |
| `input_fps` | frames into `nvstreammux` per second |
| `output_fps` | frames out of inference (and tracker) per second |
| `model_ms` | average time from nvinfer input to nvinfer output, includes waiting in its queue |
| `tracker_ms` | average ByteTrack time per frame (`bytetrack` only) |
| `people_per_frame` | average persons drawn per frame |
| `active_tracks` | distinct track IDs seen in the window |
| `lat_p50_ms` `lat_p95_ms` | decoder output to inference/tracker output |

`summary.json` has the run averages: `input_fps_mean`, `output_fps_mean`, `model_ms_mean`, `tracker_ms_mean`, `persons_per_frame`, `active_tracks_mean`. The first 5 s after the first frame are left out.
