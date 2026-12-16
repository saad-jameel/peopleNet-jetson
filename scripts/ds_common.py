import csv
import os
import signal
import sys
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst


def make(factory, name=None, **props):
    el = Gst.ElementFactory.make(factory, name)
    if el is None:
        sys.exit("cannot create element " + factory)
    for k, v in props.items():
        el.set_property(k.rstrip("_").replace("_", "-"), v)
    return el


def give_back(*paths):
    """Hand files written as root in the container back to the host user (PNB_OWNER=uid:gid)."""
    owner = os.environ.get("PNB_OWNER")
    if not owner:
        return
    uid, gid = [int(x) for x in owner.split(":")]
    for top in paths:
        for root, dirs, files in os.walk(top):
            for n in [root] + [os.path.join(root, x) for x in dirs + files]:
                try:
                    os.chown(n, uid, gid)
                except OSError:
                    pass


def to_uri(source):
    if "://" in source:
        return source
    return "file://" + os.path.abspath(source)


def percentile(values, p):
    if not values:
        return ""
    s = sorted(values)
    return round(s[min(len(s) - 1, int(len(s) * p / 100.0))], 2)


class StatsLog:
    """Per-second CSV of frame counts, latency and detections, per stream."""

    def __init__(self, path, streams=1):
        self.f = open(path, "w")
        self.w = csv.writer(self.f)
        self.w.writerow(["t_s", "stream", "frames", "fps", "lat_p50_ms", "lat_p95_ms", "objects", "tracks"])
        self.streams = streams
        self.t0 = time.time()
        self.last = self.t0
        self.reset()

    def reset(self):
        self.frames = [0] * self.streams
        self.lat = [[] for _ in range(self.streams)]
        self.objects = [0] * self.streams
        self.tracks = [set() for _ in range(self.streams)]

    def frame(self, stream=0, latency_ms=None, objects=0, track_ids=()):
        self.frames[stream] += 1
        if latency_ms is not None:
            self.lat[stream].append(latency_ms)
        self.objects[stream] += objects
        self.tracks[stream].update(track_ids)

    def flush(self):
        now = time.time()
        dt = now - self.last
        if dt <= 0:
            return True
        for i in range(self.streams):
            self.w.writerow([
                round(now - self.t0, 2), i, self.frames[i], round(self.frames[i] / dt, 2),
                percentile(self.lat[i], 50), percentile(self.lat[i], 95),
                self.objects[i], len(self.tracks[i]),
            ])
        self.f.flush()
        total = sum(self.frames) / dt
        print("t=%5.0fs  fps/stream=%s  total=%.1f" % (
            now - self.t0, ",".join("%.1f" % (n / dt) for n in self.frames), total), flush=True)
        self.last = now
        self.reset()
        return True

    def close(self):
        self.flush()
        self.f.close()


class Runner:
    """Runs a pipeline; SIGINT/SIGTERM or --duration send EOS for a clean stop."""

    def __init__(self, pipeline, duration=0, loop_file=False):
        self.pipeline = pipeline
        self.loop = GLib.MainLoop()
        self.loop_file = loop_file
        self.stopping = False
        self.exit_code = 0
        bus = pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect("message", self.on_message)
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGINT, self.stop, "SIGINT")
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, signal.SIGTERM, self.stop, "SIGTERM")
        if duration > 0:
            GLib.timeout_add_seconds(duration, self.stop, "duration reached")

    def stop(self, reason="stop"):
        if self.stopping:
            return False
        self.stopping = True
        print("stopping: " + str(reason), flush=True)
        self.pipeline.send_event(Gst.Event.new_eos())
        GLib.timeout_add_seconds(10, self.force_quit)
        return False

    def force_quit(self):
        print("EOS did not arrive in 10 s, forcing stop", flush=True)
        self.loop.quit()
        return False

    def on_message(self, bus, msg):
        t = msg.type
        if t == Gst.MessageType.EOS:
            if self.loop_file and not self.stopping:
                print("end of file, looping", flush=True)
                self.pipeline.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)
                return
            print("EOS", flush=True)
            self.loop.quit()
        elif t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print("ERROR: %s\n%s" % (err, dbg), flush=True)
            self.exit_code = 1
            self.loop.quit()
        elif t == Gst.MessageType.WARNING:
            err, _ = msg.parse_warning()
            print("WARNING: %s" % err, flush=True)

    def run(self):
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            print("pipeline failed to start", flush=True)
            return 1
        try:
            self.loop.run()
        finally:
            self.pipeline.set_state(Gst.State.NULL)
        return self.exit_code
