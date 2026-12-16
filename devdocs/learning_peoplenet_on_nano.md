# Learning notes — PeopleNet on the Jetson Nano

In `devdocs/`: goes to the personal remote, never to the org remote.

## 1. How I checked things (simple commands, run them yourself)

| Step | What I wanted to know | Command (on WSL) | What I saw |
|---|---|---|---|
| 1 | Which remote this repo uses | `git remote -v` | `origin` → `saad-jameel/peopleNet-jetson` |
| 2 | What `jetson_onenet_tailscale` is | `cat ~/.ssh/config` | Host alias → `100.127.114.35`, user `aeyron_onenet` |
| 3 | Is the Jetson online on Tailscale | `tailscale status` | `jetson-onenet` listed, not offline |
| 4 | Log in to the Jetson | `ssh jetson_onenet_tailscale` | prompt on `aeyron-onenet` |

Then on the Jetson:

| Step | What I wanted to know | Command (on Jetson) | What I saw |
|---|---|---|---|
| 5 | What is in home | `ls ~` | `onenet_v1`, `peopleNet-jetson`, `vessel_compliance` |
| 6 | The repo's remote and commit | `cd ~/peopleNet-jetson` then `git remote -v` then `git log --oneline` | same `origin`, commit `22ee669` |
| 7 | Board model | `cat /proc/device-tree/model` | Jetson Nano Developer Kit |
| 8 | JetPack / L4T version | `cat /etc/nv_tegra_release` | R32.7.6 → JetPack 4.6.x |
| 9 | TensorRT version | `dpkg -l \| grep nvinfer` | 8.2.1, CUDA 10.2 |
| 10 | Is DeepStream installed | `dpkg -l \| grep deepstream` | nothing → not installed |
| 11 | Memory and disk | `free -h` and `df -h ~` | 3.9 GB RAM, 37 GB free |
| 12 | INT8 support (see §2) | `python3` then the 3 lines below | `fast_int8 False` |
| 13 | What is running | `docker ps` | 6 `vessel_compliance` containers |

Step 12 inside `python3`:

```python
import tensorrt as trt
b = trt.Builder(trt.Logger())
print(b.platform_has_fast_fp16, b.platform_has_fast_int8)
```

Output on our Nano: `True False`.

Tip: `ssh jetson_onenet_tailscale 'ls ~'` runs one command remotely without opening a shell. That is all I did; I just chained several commands in one go to save round trips.

## 2. Why no INT8 on the Nano

| Fact | Detail |
|---|---|
| GPU | 128-core **Maxwell**, compute capability **5.3** |
| Fast INT8 needs | the `DP4A` instruction (compute 6.1+) or INT8 Tensor Cores (7.2+, e.g. Xavier, Orin) |
| Fast FP16 | Maxwell 5.3 does have it — 2× FP32 throughput |
| Proof on our board | TensorRT itself says `platform_has_fast_int8 = False` (step 12) |

So: build every engine in **FP16**. INT8 calibration files shipped with models are useless here.

## 3. What `.etlt` is

| Format | What it holds | Who makes it |
|---|---|---|
| `.pt` / `.pth` | PyTorch weights (and sometimes code) for training or inference in PyTorch | PyTorch |
| `.onnx` | Framework-neutral graph + weights, readable by TensorRT | many tools |
| `.etlt` | **Encrypted** model export (an ONNX/UFF graph inside) from NVIDIA TAO. Needs a key to open; PeopleNet's key is public (`tlt_encode`) | TAO |
| `.engine` / `.plan` | TensorRT engine compiled for **one** GPU + TensorRT version. Not portable | TensorRT / DeepStream |

`.etlt` is not "a pruned `.pt`". Pruning is a separate step (removing weak channels to shrink the network). A pruned model can be exported as `.etlt` or `.onnx`. Newer PeopleNet releases ship as `.onnx`; older ones as `.etlt`.

Flow on the Nano: `model.etlt / model.onnx` → (TensorRT builds once, FP16) → `model.engine` → DeepStream runs it.

## 4. What `trtexec` is

TensorRT's command-line tool, already on the board at `/usr/src/tensorrt/bin/trtexec`. It does two jobs:

| Job | Example |
|---|---|
| Build an engine from a model | `trtexec --onnx=model.onnx --fp16 --saveEngine=model.engine` |
| Benchmark an engine, no video at all | `trtexec --loadEngine=model.engine` → prints throughput (qps) and latency |

It gives the **model-only ceiling**: the fastest PeopleNet can possibly go on this board.

## 5. ByteTrack and BoT-SORT in DeepStream 6.0.1

| Tracker | Built into DeepStream 6.0.1? | Cost on Nano | Notes |
|---|---|---|---|
| IOU | yes | very low | box overlap only; IDs break on occlusion |
| KLT | yes | CPU | optical flow |
| NvDCF | yes | medium-high | NVIDIA's best built-in; perf config exists |
| DeepSORT | yes (6.0+) | high | needs a ReID model on the GPU |
| **ByteTrack** | **no** | low | needs a custom tracker library (DeepStream's tracker plug-in API) or Python on CPU. Community ports exist — untested |
| **BoT-SORT** | **no** | high | ByteTrack + camera-motion correction + ReID. Heavy for a Nano |

My recommendation: benchmark IOU and NvDCF first (zero code). Add ByteTrack as a custom library if it beats them on ID stability. Skip BoT-SORT on the Nano unless the camera moves — its extras target moving cameras and crowded scenes.

## 6. TAO in one paragraph

TAO Toolkit is NVIDIA's training kit: take a pretrained model like PeopleNet, fine-tune it on your own images, prune it, export it. It runs on an x86 PC with an NVIDIA GPU, not on the Jetson. We only need it if PeopleNet misses people on our camera and we want to retrain. The Jetson only ever sees the exported file.

## 7. Before each benchmark run on the Jetson

The running workload is the `vessel_compliance` Docker stack (6 containers). Stop it, run, start it again:

```bash
cd ~/vessel_compliance
docker compose stop
# run benchmark
docker compose start
```

Check nothing else is busy with `tegrastats` (Ctrl+C to quit) before starting.
