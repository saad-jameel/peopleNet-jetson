# python3 scripts/watchdog.py --run-dir runs/watch_only
import argparse
import csv
import json
import os
import re
import subprocess
import threading
import time

RAM = re.compile(r"RAM (\d+)/(\d+)MB")
SWAP = re.compile(r"SWAP (\d+)/(\d+)MB")
CPU = re.compile(r"CPU \[([^\]]*)\]")
GR3D = re.compile(r"GR3D_FREQ (\d+)%")
EMC = re.compile(r"EMC_FREQ (\d+)%")
NVDEC = re.compile(r"NVDEC (\d+)")
NVENC = re.compile(r"NVENC (\d+)")
TEMP = re.compile(r"(\w+)@([\d.]+)C")
POWER = re.compile(r"POM_5V_IN (\d+)/(\d+)")
TEMP_KEYS = ("CPU", "GPU", "thermal", "AO", "PLL")

COLUMNS = ["t_s", "ram_mb", "ram_pct", "swap_mb", "cpu_avg_pct", "cpu_max_pct", "gpu_pct", "emc_pct",
           "nvdec_mhz", "nvenc_mhz", "temp_cpu_c", "temp_gpu_c", "temp_max_c", "power_mw"]


def parse_line(line):
    r = {}
    m = RAM.search(line)
    if m:
        r["ram_mb"] = int(m.group(1))
        r["ram_pct"] = round(100.0 * int(m.group(1)) / int(m.group(2)), 1)
    m = SWAP.search(line)
    r["swap_mb"] = int(m.group(1)) if m else 0
    m = CPU.search(line)
    if m:
        loads = [int(c.split("%")[0]) for c in m.group(1).split(",") if "%" in c]
        if loads:
            r["cpu_avg_pct"] = round(sum(loads) / float(len(loads)), 1)
            r["cpu_max_pct"] = max(loads)
    for key, rx in (("gpu_pct", GR3D), ("emc_pct", EMC), ("nvdec_mhz", NVDEC), ("nvenc_mhz", NVENC)):
        m = rx.search(line)
        r[key] = int(m.group(1)) if m else 0
    temps = {k: float(v) for k, v in TEMP.findall(line)}
    r["temp_cpu_c"] = temps.get("CPU", "")
    r["temp_gpu_c"] = temps.get("GPU", "")
    picked = [temps[k] for k in TEMP_KEYS if k in temps]
    r["temp_max_c"] = max(picked) if picked else ""
    m = POWER.search(line)
    r["power_mw"] = int(m.group(1)) if m else ""
    return r


def last_fps(stats_csv):
    """Lowest per-stream fps in the newest second of pipeline.csv, or None."""
    try:
        with open(stats_csv) as f:
            rows = list(csv.DictReader(f))
    except (IOError, OSError):
        return None
    if not rows:
        return None
    t = rows[-1]["t_s"]
    return min(float(r.get("output_fps") or r["fps"]) for r in rows if r["t_s"] == t)


class Watchdog:
    def __init__(self, run_dir, limits, on_breach, stats_csv=None, target_fps=0):
        self.run_dir = run_dir
        self.limits = limits
        self.on_breach = on_breach
        self.stats_csv = stats_csv
        self.target_fps = target_fps
        self.reason = None
        self.strikes = {}
        self.fps_low_since = None
        self.swap0 = None
        self.proc = None
        self.thread = None

    def start(self):
        self.t0 = time.time()
        self.proc = subprocess.Popen(["tegrastats", "--interval", "1000"],
                                     stdout=subprocess.PIPE, universal_newlines=True)
        self.thread = threading.Thread(target=self.loop)
        self.thread.daemon = True
        self.thread.start()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait()
        if self.thread:
            self.thread.join(timeout=5)

    def loop(self):
        with open(os.path.join(self.run_dir, "system.csv"), "w") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
            w.writeheader()
            for line in self.proc.stdout:
                r = parse_line(line)
                r["t_s"] = round(time.time() - self.t0, 2)
                w.writerow(r)
                f.flush()
                if self.reason is None:
                    self.check(r)

    def strike(self, key, bad, message):
        self.strikes[key] = self.strikes.get(key, 0) + 1 if bad else 0
        if self.strikes[key] >= self.limits["breach_samples"]:
            self.trip(message)

    def check(self, r):
        L = self.limits
        if r.get("temp_max_c") != "":
            self.strike("temp", r["temp_max_c"] >= L["temp_c_max"],
                        "temperature %.1f C >= %s C" % (r["temp_max_c"], L["temp_c_max"]))
        if "ram_pct" in r:
            self.strike("ram", r["ram_pct"] >= L["ram_pct_max"],
                        "RAM %.1f%% >= %s%%" % (r["ram_pct"], L["ram_pct_max"]))
        if self.swap0 is None:
            self.swap0 = r["swap_mb"]
        grown = r["swap_mb"] - self.swap0
        self.strike("swap", grown >= L["swap_mb_max"],
                    "swap grew %d MB (from %d MB) >= %s MB" % (grown, self.swap0, L["swap_mb_max"]))
        if self.target_fps and self.stats_csv and r["t_s"] > L["warmup_seconds"]:
            fps = last_fps(self.stats_csv)
            floor = self.target_fps * L["fps_ratio_min"]
            if fps is not None and fps < floor:
                self.fps_low_since = self.fps_low_since or time.time()
                if time.time() - self.fps_low_since >= L["fps_low_seconds"]:
                    self.trip("fps %.1f < %.1f for %d s" % (fps, floor, L["fps_low_seconds"]))
            else:
                self.fps_low_since = None

    def trip(self, message):
        if self.reason is not None:
            return
        self.reason = message
        print("WATCHDOG: " + message + " -> clean stop", flush=True)
        with open(os.path.join(self.run_dir, "stop_reason.txt"), "w") as f:
            f.write(message + "\n")
        self.on_breach(message)


def load_limits(path):
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--limits", default="configs/watchdog.json")
    a = p.parse_args()
    os.makedirs(a.run_dir, exist_ok=True)
    wd = Watchdog(a.run_dir, load_limits(a.limits), lambda m: None)
    wd.start()
    try:
        wd.thread.join()
    except KeyboardInterrupt:
        wd.stop()


if __name__ == "__main__":
    main()
