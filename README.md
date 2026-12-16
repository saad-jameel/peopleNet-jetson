# peopleNet-jetson

Benchmarking NVIDIA PeopleNet on a Jetson Nano.

## Reading map

| Order | File | What it gives you |
|---|---|---|
| 1 | `README.md` | this map |
| 2 | `docs/running.md` | how to run both pipelines and the watchdog on the Jetson |
| 3 | `devdocs/` | results and decisions (empty so far) |

## Target

| Item | Value |
|---|---|
| Board | Jetson Nano Developer Kit, 4 GB |
| JetPack | L4T R32.7.6 (JetPack 4.6.x), CUDA 10.2 |
| TensorRT | 8.2.1, `trtexec` at `/usr/src/tensorrt/bin` |
| Access | `ssh jetson_onenet_tailscale` |
| Clone on board | `~/peopleNet-jetson` |
