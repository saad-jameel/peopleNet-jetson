# python3 scripts/summarize.py runs/<run-folder>
import csv
import json
import os
import re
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


def weighted(pipe, col):
    pairs = [(float(r["frames"]), float(r[col])) for r in pipe if r.get(col) not in ("", None)]
    n = sum(f for f, _ in pairs)
    return round(sum(f * v for f, v in pairs) / n, 2) if n else ""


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


def phases(run_dir, pipe, system):
    """Averages per phase: phase k runs while k sources are added; first WARMUP_S of each phase left out."""
    try:
        with open(os.path.join(run_dir, "pipeline.log")) as f:
            starts = [float(t) for t in re.findall(r"source \d+ added at t=([\d.]+) s", f.read())]
    except (IOError, OSError):
        return []
    if len(starts) < 2:
        return []
    out = []
    for k, t_a in enumerate(starts):
        t_b = starts[k + 1] if k + 1 < len(starts) else float("inf")
        inside = lambda r: t_a + WARMUP_S < float(r["t_s"]) <= t_b
        p = [r for r in pipe if inside(r)]
        sy = [r for r in system if inside(r)]
        streams = sorted(set(r["stream"] for r in p))
        totals = {}
        for r in p:
            totals[r["t_s"]] = totals.get(r["t_s"], 0) + float(r["output_fps"])
        out.append({
            "streams_added": k + 1,
            "t_from_s": t_a, "t_to_s": t_b if t_b != float("inf") else peak(r["t_s"] for r in p),
            "input_fps_per_stream": {x: mean(r["input_fps"] for r in p if r["stream"] == x) for x in streams},
            "output_fps_per_stream": {x: mean(r["output_fps"] for r in p if r["stream"] == x) for x in streams},
            "output_fps_total_mean": mean(totals.values()),
            "model_ms_mean": weighted(p, "model_ms"),
            "tracker_ms_mean": weighted(p, "tracker_ms"),
            "gpu_pct_mean": mean(r["gpu_pct"] for r in sy),
            "cpu_avg_pct_mean": mean(r["cpu_avg_pct"] for r in sy),
            "ram_pct_max": peak(r["ram_pct"] for r in sy),
            "ram_mb_max": peak(r["ram_mb"] for r in sy),
            "temp_max_c": peak(r["temp_max_c"] for r in sy),
        })
    return out


def summarize(run_dir, target_fps=0, watchdog_reason=None, exit_code=0):
    pipe = rows(os.path.join(run_dir, "pipeline.csv"))
    staged = phases(run_dir, pipe, rows(os.path.join(run_dir, "system.csv")))
    started = [float(r["t_s"]) for r in pipe if int(r["frames"]) > 0]
    t_first = started[0] if started else 0
    pipe = [r for r in pipe if float(r["t_s"]) > t_first + WARMUP_S]
    system = rows(os.path.join(run_dir, "system.csv"))
    streams = sorted(set(r["stream"] for r in pipe))
    for r in pipe:
        r.setdefault("fps", r.get("output_fps"))
    per_stream = {s: mean(r["fps"] for r in pipe if r["stream"] == s) for s in streams}
    totals = {}
    for r in pipe:
        totals[r["t_s"]] = totals.get(r["t_s"], 0) + float(r["fps"])
    frames = sum(int(r["frames"]) for r in pipe)
    if pipe and "people_per_frame" in pipe[0]:
        objects = sum(int(r["frames"]) * float(r["people_per_frame"] or 0) for r in pipe)
    else:
        objects = sum(int(r["objects"]) for r in pipe)
    s = {
        "run": os.path.basename(run_dir.rstrip("/")),
        "seconds_measured": len(set(r["t_s"] for r in pipe)),
        "streams": len(streams),
        "fps_per_stream_mean": per_stream,
        "fps_per_stream_min": min(per_stream.values()) if per_stream else 0,
        "fps_total_mean": mean(totals.values()),
        "target_fps": target_fps,
        "input_fps_mean": mean(r.get("input_fps") for r in pipe),
        "output_fps_mean": mean(r["fps"] for r in pipe),
        "model_ms_mean": weighted(pipe, "model_ms"),
        "tracker_ms_mean": weighted(pipe, "tracker_ms"),
        "active_tracks_mean": mean(r.get("active_tracks") for r in pipe),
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
    if staged:
        s["phases"] = staged
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(s, f, indent=2)
    return s


def print_summary(s):
    print("\n--- summary: %s" % s["run"])
    for k, v in s.items():
        if k == "phases":
            for ph in v:
                print("phase %-16s %s" % (ph["streams_added"], ph))
        elif k != "run":
            print("%-22s %s" % (k, v))


if __name__ == "__main__":
    print_summary(summarize(sys.argv[1]))
