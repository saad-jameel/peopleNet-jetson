# python3 scripts/bench.py peoplenet --source videos/clip.mp4 --output none --tracker iou
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import summarize, print_summary
from watchdog import Watchdog, load_limits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = {"peoplenet": "scripts/pipeline_peoplenet.py", "decode": "scripts/pipeline_decode.py"}
CREDENTIALS = re.compile(r"(rtsps?://)[^/@\s]+@")


def redact(text):
    """rtsp://user:pass@host becomes rtsp://***@host."""
    return CREDENTIALS.sub(r"\1***@", text)


def read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (IOError, OSError):
        return ""


def sh(cmd):
    try:
        return subprocess.check_output(cmd, universal_newlines=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def board_state():
    gpu = "/sys/devices/57000000.gpu/devfreq/57000000.gpu/"
    cpu = "/sys/devices/system/cpu/cpu0/cpufreq/"
    return {
        "l4t": read("/etc/nv_tegra_release").splitlines()[0] if read("/etc/nv_tegra_release") else "",
        "nvpmodel": read("/var/lib/nvpmodel/status"),
        "gpu_freq_hz": {"cur": read(gpu + "cur_freq"), "max": read(gpu + "max_freq")},
        "cpu_freq_khz": {"cur": read(cpu + "scaling_cur_freq"), "max": read(cpu + "scaling_max_freq")},
        "git_commit": sh(["git", "-C", REPO, "rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(sh(["git", "-C", REPO, "status", "--porcelain"])),
        "other_containers": [c for c in sh(["docker", "ps", "--format", "{{.Names}}"]).splitlines()
                             if not c.startswith("pnb_")],
    }


def repo_path(p):
    if "://" in p:
        return p
    full = os.path.abspath(p)
    if not full.startswith(REPO + os.sep):
        sys.exit("source must be inside %s (it is mounted as /work): %s" % (REPO, p))
    if not os.path.exists(full):
        sys.exit("source not found: " + p)
    return os.path.relpath(full, REPO)


def run_one(mode, pipe_args, run_dir, a, limits):
    os.makedirs(run_dir)
    rel = os.path.relpath(run_dir, REPO)
    name = "pnb_" + os.path.basename(run_dir).replace(":", "")
    meta = {"mode": mode, "pipeline_args": [redact(x) for x in pipe_args], "target_fps": a.target_fps,
            "limits": limits, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta.update(board_state())
    with open(os.path.join(run_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if meta["other_containers"]:
        print("NOTE: other containers are running: " + ", ".join(meta["other_containers"]))

    stopping = threading.Event()

    def stop(reason):
        if stopping.is_set():
            return
        stopping.set()
        print("stopping container (%s)" % reason, flush=True)
        subprocess.call(["docker", "stop", "-t", str(limits["stop_timeout_seconds"]), name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    wd = Watchdog(run_dir, limits, lambda m: threading.Thread(target=stop, args=(m,)).start(),
                  os.path.join(run_dir, "pipeline.csv"), a.target_fps)
    wd.start()
    cmd = ["docker", "run", "--rm", "--name", name, "--runtime", "nvidia", "--network", "host",
           "--oom-score-adj", "500", "-e", "PNB_OWNER=%d:%d" % (os.getuid(), os.getgid()),
           "-e", "PNB_T0=%.3f" % wd.t0, "-v", REPO + ":/work", "-w", "/work", a.image,
           "python3", SCRIPTS[mode]] + pipe_args + ["--run-dir", rel]
    old = signal.signal(signal.SIGINT, lambda *_: threading.Thread(target=stop, args=("Ctrl+C",)).start())
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    with open(os.path.join(run_dir, "pipeline.log"), "w") as log:
        for line in proc.stdout:
            line = redact(line)
            sys.stdout.write(line)
            log.write(line)
    code = proc.wait()
    signal.signal(signal.SIGINT, old)
    wd.stop()

    s = summarize(run_dir, a.target_fps, wd.reason, code)
    print_summary(s)
    return s


def ramp(pipe_args, a, limits):
    first, last = [int(x) for x in a.ramp.split(":")]
    parent = os.path.join(REPO, "runs", time.strftime("%Y%m%d_%H%M%S") + "_decode_ramp_" + a.name)
    os.makedirs(parent)
    rows = []
    for n in range(first, last + 1):
        print("\n=== %d copies ===" % n, flush=True)
        s = run_one("decode", pipe_args + ["--copies", str(n), "--duration", str(a.step_seconds)],
                    os.path.join(parent, "copies_%02d" % n), a, limits)
        rows.append({"copies": n, "fps_per_stream_min": s["fps_per_stream_min"],
                     "fps_total": s["fps_total_mean"], "gpu_pct_mean": s["gpu_pct_mean"],
                     "cpu_avg_pct_mean": s["cpu_avg_pct_mean"], "nvdec_mhz_max": s["nvdec_mhz_max"],
                     "temp_max_c": s["temp_max_c"], "ram_pct_max": s["ram_pct_max"],
                     "stop_reason": s["stop_reason"]})
        if s["stop_reason"] not in ("duration", "end of file"):
            print("ramp ended: " + s["stop_reason"])
            break
        if a.target_fps and s["fps_per_stream_min"] < a.target_fps * a.keep_up:
            print("ramp ended: %d copies cannot hold %.0f fps each" % (n, a.target_fps))
            break
    with open(os.path.join(parent, "ramp.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\ncopies  min fps/stream  total fps  GPU%  CPU%  NVDEC MHz  max C  stop")
    for r in rows:
        print("%6d  %14s  %9s  %4s  %4s  %9s  %5s  %s" % (
            r["copies"], r["fps_per_stream_min"], r["fps_total"], r["gpu_pct_mean"],
            r["cpu_avg_pct_mean"], r["nvdec_mhz_max"], r["temp_max_c"], r["stop_reason"]))
    print("\nresults: " + os.path.relpath(parent, REPO))


def main():
    p = argparse.ArgumentParser(description="Run a pipeline in DeepStream Docker under the watchdog. "
                                            "Unknown options go to the pipeline script.")
    p.add_argument("mode", choices=["peoplenet", "decode"])
    p.add_argument("--source", required=True, action="append", help="repeat it or give a comma list")
    p.add_argument("--name", default="run")
    p.add_argument("--target-fps", type=float, default=20)
    p.add_argument("--limits", default=os.path.join(REPO, "configs/watchdog.json"))
    p.add_argument("--image", default="pnb-ds:6.0.1")
    p.add_argument("--ramp", help="decode only: first:last copies, e.g. 1:16")
    p.add_argument("--step-seconds", type=int, default=60)
    p.add_argument("--keep-up", type=float, default=0.95, help="ramp stops below this share of target fps")
    a, rest = p.parse_known_args()
    limits = load_limits(a.limits)
    sources = [x for s in a.source for x in s.split(",") if x]
    if a.mode == "decode" and len(sources) > 1:
        sys.exit("decode takes one --source; use --copies")
    pipe_args = []
    for x in sources:
        pipe_args += ["--source", repo_path(x)]
    pipe_args += rest

    if a.ramp:
        if a.mode != "decode":
            sys.exit("--ramp works with decode only")
        ramp(pipe_args, a, limits)
        return
    run_dir = os.path.join(REPO, "runs", time.strftime("%Y%m%d_%H%M%S") + "_%s_%s" % (a.mode, a.name))
    s = run_one(a.mode, pipe_args, run_dir, a, limits)
    print("results: " + os.path.relpath(run_dir, REPO))
    sys.exit(0 if s["exit_code"] == 0 else 1)


if __name__ == "__main__":
    main()
