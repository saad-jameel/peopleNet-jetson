# python3 scripts/pipeline_peoplenet.py --source videos/clip.mp4 --output none --tracker iou --run-dir runs/test
import argparse
import os
import sys
import time

import pyds
from ds_common import Gst, GLib, Runner, StatsLog, give_back, make, to_uri

DS = "/opt/nvidia/deepstream/deepstream-6.0"
TRACKERS = {
    "iou": DS + "/samples/configs/deepstream-app/config_tracker_IOU.yml",
    "nvdcf": DS + "/samples/configs/deepstream-app/config_tracker_NvDCF_perf.yml",
}
PERSON = 0


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="video file path or rtsp:// url")
    p.add_argument("--output", default="none", choices=["none", "osd", "file", "rtsp"])
    p.add_argument("--tracker", default="iou", choices=["none", "iou", "nvdcf"])
    p.add_argument("--interval", type=int, default=0, help="frames skipped between inferences")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--pgie", default="configs/peoplenet_pgie.txt")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--duration", type=int, default=0, help="seconds, 0 = until end of file")
    p.add_argument("--loop", action="store_true", help="restart the file at its end")
    p.add_argument("--realtime", action="store_true", help="play a file at its own frame rate")
    p.add_argument("--rtsp-latency", type=int, default=200)
    p.add_argument("--rtsp-port", type=int, default=8555)
    p.add_argument("--bitrate", type=int, default=4000000)
    return p.parse_args()


class Probes:
    def __init__(self, stats):
        self.stats = stats
        self.t_in = {}

    def on_decoded(self, pad, info):
        buf = info.get_buffer()
        if buf is not None:
            self.t_in[buf.pts] = time.time()
            if len(self.t_in) > 2000:
                self.t_in.clear()
        return Gst.PadProbeReturn.OK

    def on_done(self, pad, info):
        buf = info.get_buffer()
        if buf is None:
            return Gst.PadProbeReturn.OK
        batch = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
        if batch is None:
            return Gst.PadProbeReturn.OK
        l_frame = batch.frame_meta_list
        now = time.time()
        while l_frame is not None:
            fm = pyds.NvDsFrameMeta.cast(l_frame.data)
            t0 = self.t_in.pop(fm.buf_pts, None)
            lat = (now - t0) * 1000.0 if t0 is not None else None
            n, ids = 0, []
            l_obj = fm.obj_meta_list
            while l_obj is not None:
                om = pyds.NvDsObjectMeta.cast(l_obj.data)
                if om.class_id == PERSON:
                    n += 1
                    if om.object_id != 0xFFFFFFFFFFFFFFFF:
                        ids.append(om.object_id)
                l_obj = l_obj.next
            self.stats.frame(fm.pad_index, lat, n, ids)
            l_frame = l_frame.next
        return Gst.PadProbeReturn.OK


def build(a, probes):
    pipe = Gst.Pipeline()
    live = a.source.startswith("rtsp://")

    src = make("uridecodebin", "src", uri=to_uri(a.source))
    if live:
        def setup(_, source):
            if source.find_property("latency") is not None:
                source.set_property("latency", a.rtsp_latency)
                source.set_property("drop-on-latency", True)
        src.connect("source-setup", setup)

    mux = make("nvstreammux", "mux", batch_size=1, width=a.width, height=a.height,
               batched_push_timeout=40000, live_source=live)
    pgie = make("nvinfer", "pgie", config_file_path=a.pgie, interval=a.interval)
    pipe.add(src)
    pipe.add(mux)
    pipe.add(pgie)
    chain = [mux, pgie]

    if a.tracker != "none":
        trk = make("nvtracker", "tracker", tracker_width=640, tracker_height=384,
                   ll_lib_file=DS + "/lib/libnvds_nvmultiobjecttracker.so",
                   ll_config_file=TRACKERS[a.tracker], enable_batch_process=True)
        pipe.add(trk)
        chain.append(trk)

    sync = a.realtime
    if a.output == "none":
        tail = [make("fakesink", "sink", sync=sync)]
    else:
        tail = [make("nvvideoconvert", "conv1"), make("nvdsosd", "osd")]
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

    def on_pad(_, pad):
        caps = pad.get_current_caps() or pad.query_caps(None)
        name = caps.get_structure(0).get_name()
        if not name.startswith("video"):
            return
        if not caps.get_features(0).contains("memory:NVMM"):
            print("WARNING: decoder is not hardware (no NVMM)", flush=True)
        sink = mux.get_request_pad("sink_0")
        pad.link(sink)
        sink.add_probe(Gst.PadProbeType.BUFFER, probes.on_decoded)
    src.connect("pad-added", on_pad)

    last_infer.get_static_pad("src").add_probe(Gst.PadProbeType.BUFFER, probes.on_done)
    return pipe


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
    stats = StatsLog(os.path.join(a.run_dir, "pipeline.csv"))
    probes = Probes(stats)
    pipe = build(a, probes)
    server = start_rtsp_server(a.rtsp_port) if a.output == "rtsp" else None
    GLib.timeout_add_seconds(1, stats.flush)
    loop_file = a.loop and not a.source.startswith("rtsp://")
    try:
        code = Runner(pipe, a.duration, loop_file).run()
    finally:
        stats.close()
        give_back(a.run_dir, "models")
    sys.exit(code)


if __name__ == "__main__":
    main()
