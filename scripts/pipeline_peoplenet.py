# python3 scripts/pipeline_peoplenet.py --source videos/clip.mp4 --output none --tracker iou --run-dir runs/test
import argparse
import collections
import csv
import math
import os
import re
import sys
import time

import pyds
from ds_common import Gst, GLib, Runner, give_back, make, percentile, to_uri

DS = "/opt/nvidia/deepstream/deepstream-6.0"
TRACKERS = {
    "iou": DS + "/samples/configs/deepstream-app/config_tracker_IOU.yml",
    "nvdcf": DS + "/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml",
}
PGIE = {"default": "configs/peoplenet_pgie.txt", "bytetrack": "configs/peoplenet_pgie_bytetrack.txt"}
PERSON = 0
UNTRACKED = 0xFFFFFFFFFFFFFFFF
COLUMNS = ["t_s", "stream", "frames", "input_fps", "output_fps", "model_ms", "tracker_ms",
           "people_per_frame", "active_tracks", "lat_p50_ms", "lat_p95_ms"]


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, action="append",
                   help="video file or rtsp:// url; repeat it or give a comma list for several")
    p.add_argument("--stagger", type=float, default=0, help="seconds between adding each next source")
    p.add_argument("--output", default="none", choices=["none", "osd", "file", "rtsp"])
    p.add_argument("--tracker", default="iou", choices=["none", "iou", "nvdcf", "bytetrack"])
    p.add_argument("--no-model", action="store_true", help="decode and mux only: no nvinfer, no tracker")
    p.add_argument("--interval", type=int, default=0, help="frames skipped between inferences")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--pgie", help="nvinfer config; default depends on --tracker")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--duration", type=int, default=0, help="seconds, 0 = until end of file")
    p.add_argument("--loop", action="store_true", help="restart the file at its end")
    p.add_argument("--realtime", action="store_true", help="play a file at its own frame rate")
    p.add_argument("--mux-timeout-us", type=int, default=10000, help="nvstreammux sends a part batch after this")
    p.add_argument("--rtsp-latency", type=int, default=200)
    p.add_argument("--rtsp-port", type=int, default=8555)
    p.add_argument("--bitrate", type=int, default=4000000)
    a = p.parse_args()
    a.sources = [x for s in a.source for x in s.split(",") if x]
    if a.no_model:
        a.tracker = "none"
    if a.pgie is None:
        a.pgie = PGIE["bytetrack" if a.tracker == "bytetrack" else "default"]
    return a


class Window:
    """Sums for one stream over one time window, written as one CSV row."""

    def __init__(self):
        self.t_start = time.time()
        self.inputs = 0
        self.frames = 0
        self.model_ms = []
        self.tracker_ms = []
        self.people = 0
        self.lat = []
        self.track_ids = set()

    def row(self, now, t0, stream, tracked, model):
        dt = max(now - self.t_start, 1e-6)
        avg = lambda v: round(sum(v) / len(v), 2) if v else ""
        return [round(now - t0, 2), stream, self.frames, round(self.inputs / dt, 2), round(self.frames / dt, 2),
                avg(self.model_ms), avg(self.tracker_ms),
                round(self.people / float(self.frames), 2) if self.frames and model else "",
                len(self.track_ids) if tracked else "",
                percentile(self.lat, 50), percentile(self.lat, 95)]


class Stats:
    """pipeline.csv every second, pipeline_10s.csv every 10 s, one row per active stream."""

    def __init__(self, run_dir, tracked, model=True):
        self.tracked = tracked
        self.model_on = model
        self.t0 = float(os.environ.get("PNB_T0") or time.time())
        self.files = []
        self.writers = []
        for name in ("pipeline.csv", "pipeline_10s.csv"):
            f = open(os.path.join(run_dir, name), "w")
            w = csv.writer(f)
            w.writerow(COLUMNS)
            self.files.append(f)
            self.writers.append(w)
        self.win = [{}, {}]
        self.ticks = 0
        self.in_times = {}
        self.out_times = {}

    def add_stream(self, s):
        for w in self.win:
            w[s] = Window()
        self.in_times[s] = collections.deque()
        self.out_times[s] = collections.deque()

    def input_frame(self, s):
        self.in_times[s].append(time.time())
        for w in self.win:
            w[s].inputs += 1

    def model(self, ms, streams):
        for w in self.win:
            for s in streams:
                w[s].model_ms.append(ms)

    def tracker(self, ms, s):
        for w in self.win:
            w[s].tracker_ms.append(ms)

    def output_frame(self, s, people, latency_ms, track_ids):
        self.out_times[s].append(time.time())
        for w in self.win:
            x = w[s]
            x.frames += 1
            x.people += people
            if latency_ms is not None:
                x.lat.append(latency_ms)
            x.track_ids.update(track_ids)

    def rolling(self, s):
        """Input and output fps of one stream over the last second."""
        edge = time.time() - 1.0
        for q in (self.in_times[s], self.out_times[s]):
            while q and q[0] < edge:
                q.popleft()
        return len(self.in_times[s]), len(self.out_times[s])

    def write(self, i):
        now = time.time()
        rows = []
        for s in sorted(self.win[i]):
            rows.append(self.win[i][s].row(now, self.t0, s, self.tracked, self.model_on))
            self.writers[i].writerow(rows[-1])
            self.win[i][s] = Window()
        self.files[i].flush()
        return rows

    def flush(self):
        rows = self.write(0)
        self.ticks += 1
        if self.ticks % 10 == 0:
            self.write(1)
        for r in rows:
            print("t=%5.0fs  stream=%s  in=%s fps  out=%s fps  model=%s ms  tracker=%s ms  people=%s" % (
                r[0], r[1], r[3], r[4], r[5], r[6], r[7]), flush=True)
        return True

    def close(self):
        if self.win[0] and time.time() - min(w.t_start for w in self.win[0].values()) >= 0.5:
            self.write(0)
        if any(w.frames for w in self.win[1].values()):
            self.write(1)
        for f in self.files:
            f.close()


def batch_of(info):
    buf = info.get_buffer()
    if buf is None:
        return None
    return pyds.gst_buffer_get_nvds_batch_meta(hash(buf))


def frames_of(batch):
    l_frame = batch.frame_meta_list
    while l_frame is not None:
        yield pyds.NvDsFrameMeta.cast(l_frame.data)
        l_frame = l_frame.next


def objects_of(fm):
    out = []
    l_obj = fm.obj_meta_list
    while l_obj is not None:
        out.append(pyds.NvDsObjectMeta.cast(l_obj.data))
        l_obj = l_obj.next
    return out


class Probes:
    def __init__(self, stats, tracker_kind, overlay, people_line=True, tiles=1):
        self.stats = stats
        self.overlay = overlay
        self.tiles = tiles
        self.people_line = people_line
        self.t_in = {}
        self.t_infer = {}
        self.bytetrack = tracker_kind == "bytetrack"
        self.trackers = {}

    def on_decoded(self, pad, info, stream):
        buf = info.get_buffer()
        if buf is not None:
            self.t_in[(stream, buf.pts)] = time.time()
            if len(self.t_in) > 6000:
                self.t_in.clear()
            self.stats.input_frame(stream)
        return Gst.PadProbeReturn.OK

    def on_infer_in(self, pad, info):
        batch = batch_of(info)
        if batch is not None:
            fms = list(frames_of(batch))
            if fms:
                self.t_infer[(fms[0].pad_index, fms[0].frame_num)] = time.time()
            if len(self.t_infer) > 2000:
                self.t_infer.clear()
        return Gst.PadProbeReturn.OK

    def on_infer_out(self, pad, info):
        batch = batch_of(info)
        if batch is not None:
            fms = list(frames_of(batch))
            if fms:
                t = self.t_infer.pop((fms[0].pad_index, fms[0].frame_num), None)
                if t is not None:
                    self.stats.model((time.time() - t) * 1000.0, set(fm.pad_index for fm in fms))
        return Gst.PadProbeReturn.OK

    def tracker_for(self, stream):
        if stream not in self.trackers:
            from bytetrack import ByteTracker
            self.trackers[stream] = ByteTracker(track_thresh=0.5, match_thresh=0.8, track_buffer=30)
        return self.trackers[stream]

    def track(self, fm):
        t = time.time()
        objs = objects_of(fm)
        dets = []
        for om in objs:
            if om.class_id == PERSON:
                r = om.rect_params
                dets.append(((r.left, r.top, r.width, r.height), om.confidence, om))
        keep = {}
        for trk in self.tracker_for(fm.pad_index).update(dets):
            keep[id(trk.det)] = trk.track_id
        for om in objs:
            if om.class_id != PERSON:
                continue
            tid = keep.get(id(om))
            if tid is None:
                pyds.nvds_remove_obj_meta_from_frame(fm, om)
            else:
                om.object_id = tid
                om.text_params.display_text = "ID %d" % tid
        self.stats.tracker((time.time() - t) * 1000.0, fm.pad_index)

    def on_done(self, pad, info):
        batch = batch_of(info)
        if batch is None:
            return Gst.PadProbeReturn.OK
        for fm in frames_of(batch):
            if self.bytetrack:
                self.track(fm)
            n, ids = 0, []
            for om in objects_of(fm):
                if om.class_id == PERSON:
                    n += 1
                    om.rect_params.border_color.set(0.0, 1.0, 0.0, 1.0)
                    om.rect_params.border_width = 3
                    if om.object_id != UNTRACKED:
                        ids.append(om.object_id)
            t0 = self.t_in.pop((fm.pad_index, fm.buf_pts), None)
            lat = (time.time() - t0) * 1000.0 if t0 is not None else None
            self.stats.output_frame(fm.pad_index, n, lat, ids)
            if self.overlay:
                self.draw(batch, fm, n)
        return Gst.PadProbeReturn.OK

    def draw(self, batch, fm, people):
        fps_in, fps_out = self.stats.rolling(fm.pad_index)
        dm = pyds.nvds_acquire_display_meta_from_pool(batch)
        lines = ["Input FPS: %d" % fps_in, "Output FPS: %d" % fps_out]
        if self.people_line:
            lines.append("People: %d" % people)
        dm.num_labels = len(lines)
        for i, text in enumerate(lines):
            tp = dm.text_params[i]
            tp.display_text = text
            tp.x_offset = 12 * self.tiles
            tp.y_offset = (12 + 34 * i) * self.tiles
            tp.font_params.font_name = "Serif"
            tp.font_params.font_size = 18
            tp.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
            tp.set_bg_clr = 1
            tp.text_bg_clr.set(0.0, 0.0, 0.0, 0.6)
        pyds.nvds_add_display_meta_to_frame(fm, dm)


def engine_for(pgie, batch):
    """Engine path of the pgie config with its _bN suffix set to this batch size."""
    with open(pgie) as f:
        for line in f:
            if line.startswith("model-engine-file="):
                return re.sub(r"_b\d+\.engine$", "_b%d.engine" % batch, line.split("=", 1)[1].strip())
    return None


def add_source(pipe, mux, a, probes, i):
    """Adds source i to the pipeline, also while it is playing."""
    uri = a.sources[i]
    src = make("uridecodebin", "src_%d" % i, uri=to_uri(uri))
    if uri.startswith("rtsp://"):
        def setup(_, source):
            if source.find_property("latency") is not None:
                source.set_property("latency", a.rtsp_latency)
                source.set_property("drop-on-latency", True)
        src.connect("source-setup", setup)

    def on_pad(_, pad):
        caps = pad.get_current_caps() or pad.query_caps(None)
        if not caps.get_structure(0).get_name().startswith("video"):
            return
        if not caps.get_features(0).contains("memory:NVMM"):
            print("WARNING: decoder %d is not hardware (no NVMM)" % i, flush=True)
        sink = mux.get_request_pad("sink_%d" % i)
        pad.link(sink)
        sink.add_probe(Gst.PadProbeType.BUFFER, probes.on_decoded, i)
    src.connect("pad-added", on_pad)
    probes.stats.add_stream(i)
    pipe.add(src)
    if pipe.get_state(0)[1] == Gst.State.PLAYING:
        src.sync_state_with_parent()
    print("source %d added at t=%.1f s: %s" % (i, time.time() - probes.stats.t0, uri), flush=True)


def build(a, probes):
    pipe = Gst.Pipeline()
    n = len(a.sources)
    live = all(x.startswith("rtsp://") for x in a.sources)

    mux = make("nvstreammux", "mux", batch_size=n, width=a.width, height=a.height,
               batched_push_timeout=a.mux_timeout_us, live_source=live)
    pipe.add(mux)
    chain = [mux]
    pgie = None
    if not a.no_model:
        pgie = make("nvinfer", "pgie", config_file_path=a.pgie, interval=a.interval)
        if n > 1:
            engine = engine_for(a.pgie, n)
            pgie.set_property("batch-size", n)
            if engine:
                pgie.set_property("model-engine-file", engine)
                print("batch %d engine: %s%s" % (n, engine, "" if os.path.exists(engine) else
                                                 " (missing: nvinfer builds one, several minutes)"), flush=True)
        pipe.add(pgie)
        chain.append(pgie)

    if a.tracker in TRACKERS:
        trk = make("nvtracker", "tracker", tracker_width=640, tracker_height=384,
                   ll_lib_file=DS + "/lib/libnvds_nvmultiobjecttracker.so",
                   ll_config_file=TRACKERS[a.tracker], enable_batch_process=True)
        pipe.add(trk)
        chain.append(trk)

    sync = a.realtime
    if a.output == "none":
        tail = [make("fakesink", "sink", sync=sync)]
    else:
        tail = []
        if n > 1:
            tail.append(make("nvmultistreamtiler", "tiler", rows=probes.tiles, columns=probes.tiles,
                             width=a.width, height=a.height))
        tail += [make("nvvideoconvert", "conv1"), make("nvdsosd", "osd")]
        if a.output == "osd":
            tail.append(make("fakesink", "sink", sync=sync))
        else:
            tail += [make("nvvideoconvert", "conv2"),
                     make("capsfilter", caps=Gst.Caps.from_string("video/x-raw(memory:NVMM), format=I420")),
                     make("nvv4l2h264enc", "enc", bitrate=a.bitrate, insert_sps_pps=1, iframeinterval=30)]
            if a.output == "file":
                tail += [make("h264parse"), make("qtmux"),
                         make("filesink", "sink", location=os.path.join(a.run_dir, "output.mp4"), sync=sync)]
            else:
                tail += [make("rtph264pay", config_interval=1),
                         make("udpsink", "sink", host="127.0.0.1", port=5400, sync=sync, async_=False)]
    last_infer = chain[-1]
    for el in tail:
        pipe.add(el)
    chain += tail
    for x, y in zip(chain, chain[1:]):
        if not x.link(y):
            sys.exit("cannot link %s -> %s" % (x.get_name(), y.get_name()))

    if pgie is not None:
        pgie.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, probes.on_infer_in)
        pgie.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, probes.on_infer_out)
    last_infer.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, probes.on_done)
    add_source(pipe, mux, a, probes, 0)
    return pipe, mux


def start_rtsp_server(port):
    import gi
    gi.require_version("GstRtspServer", "1.0")
    from gi.repository import GstRtspServer
    server = GstRtspServer.RTSPServer.new()
    server.props.service = str(port)
    factory = GstRtspServer.RTSPMediaFactory.new()
    factory.set_launch(
        '( udpsrc name=pay0 port=5400 buffer-size=524288 '
        'caps="application/x-rtp, media=video, clock-rate=90000, encoding-name=H264, payload=96" )')
    factory.set_shared(True)
    server.get_mount_points().add_factory("/peoplenet", factory)
    server.attach(None)
    print("output stream: rtsp://<jetson-ip>:%d/peoplenet" % port, flush=True)
    return server


def main():
    a = parse()
    os.makedirs(a.run_dir, exist_ok=True)
    Gst.init(None)
    print("model: off (--no-model)" if a.no_model else "pgie config: " + a.pgie, flush=True)
    stats = Stats(a.run_dir, tracked=a.tracker != "none", model=not a.no_model)
    tiles = int(math.ceil(math.sqrt(len(a.sources))))
    probes = Probes(stats, a.tracker, overlay=a.output != "none", people_line=not a.no_model, tiles=tiles)
    pipe, mux = build(a, probes)
    server = start_rtsp_server(a.rtsp_port) if a.output == "rtsp" else None
    GLib.timeout_add_seconds(1, stats.flush)
    loop_file = a.loop and not any(x.startswith("rtsp://") for x in a.sources)
    runner = Runner(pipe, a.duration, loop_file)

    def later(i):
        if not runner.stopping:
            add_source(pipe, mux, a, probes, i)
        return False
    for i in range(1, len(a.sources)):
        GLib.timeout_add(int(a.stagger * 1000 * i), later, i)
    try:
        code = runner.run()
    finally:
        stats.close()
        give_back(a.run_dir, "models")
    sys.exit(code)


if __name__ == "__main__":
    main()
