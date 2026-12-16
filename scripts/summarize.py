# python3 scripts/summarize.py runs/<run-folder>
import csv
import json
import os
import sys

WARMUP_S = 5


def rows(path):
    try:
        with open(path) as f:
            return list(csv.DictReader(f))
    except (IOError, OSError):
        return []


def num(values):
    return [float(v) for v in values if v not in ("", None)]


def mean(values):
    v = num(values)
    return round(sum(v) / len(v), 1) if v else ""


def peak(values):
    v = num(values)
    return round(max(v), 1) if v else ""


def stop_reason(run_dir, watchdog_reason, exit_code):
    if watchdog_reason:
        return "watchdog: " + watchdog_reason
    log = ""
    try:
        with open(os.path.join(run_dir, "pipeline.log")) as f:
            log = f.read()
    except (IOError, OSError):
        pass
    if "ERROR:" in log or exit_code not in (0, None):
        return "error (see pipeline.log)"
    if "stopping: duration reached" in log:
        return "duration"
    if "stopping: SIGINT" in log or "stopping: SIGTERM" in log:
        return "stopped by user"
    return "end of file"


def summarize(run_dir, target_fps=0, watchdog_reason=None, exit_code=0):
    pipe = [r for r in rows(os.path.join(run_dir, "pipeline.csv")) if float(r["t_s"]) > WARMUP_S]
    system = rows(os.path.join(run_dir, "system.csv"))
    streams = sorted(set(r["stream"] for r in pipe))
    per_stream = {s: mean(r["fps"] for r in pipe if r["stream"] == s) for s in streams}
    totals = {}
    for r in pipe:
        totals[r["t_s"]] = totals.get(r["t_s"], 0) + float(r["fps"])
    frames = sum(int(r["frames"]) for r in pipe)
    objects = sum(int(r["objects"]) for r in pipe)
    s = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "seconds_measured": len(set(r["t_s"] for r in pipe)),
        "streams": len(streams),
        "fps_per_stream_mean": per_stream,
        "fps_per_stream_min": min(per_stream.values()) if per_stream else 0,
        "fps_total_mean": mean(totals.values()),
        "target_fps": target_fps,
        "latency_p50_ms": mean(r["lat_p50_ms"] for r in pipe),
        "latency_p95_ms": peak(r["lat_p95_ms"] for r in pipe),
        "persons_per_frame": round(objects / float(frames), 2) if frames else "",
        "gpu_pct_mean": mean(r["gpu_pct"] for r in system),
        "cpu_avg_pct_mean": mean(r["cpu_avg_pct"] for r in system),
        "cpu_max_pct_peak": peak(r["cpu_max_pct"] for r in system),
        "ram_pct_max": peak(r["ram_pct"] for r in system),
        "swap_mb_max": peak(r["swap_mb"] for r in system),
        "temp_max_c": peak(r["temp_max_c"] for r in system),
        "nvdec_mhz_max": peak(r["nvdec_mhz"] for r in system),
        "nvenc_mhz_max": peak(r["nvenc_mhz"] for r in system),
        "power_mw_mean": mean(r["power_mw"] for r in system) or "not measured (needs root)",
        "stop_reason": stop_reason(run_dir, watchdog_reason, exit_code),
        "exit_code": exit_code,
    }
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    return s


def print_summary(s):
    print("\n--- summary: %s" % s["run"])
    for k, v in s.items():
        if k != "run":
            print("%-22s %s" % (k, v))


if __name__ == "__main__":
    print_summary(summarize(sys.argv[1]))
