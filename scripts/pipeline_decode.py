# python3 scripts/pipeline_decode.py --source rtsp://127.0.0.1:8554/cam --copies 4 --run-dir runs/test
import argparse
import os
import sys

from ds_common import Gst, GLib, Runner, StatsLog, give_back, make


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="rtsp:// url or .mp4 file")
    p.add_argument("--copies", type=int, default=1, help="how many hardware decoders get the stream")
    p.add_argument("--codec", default="h264", choices=["h264", "h265"])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--duration", type=int, default=0)
    p.add_argument("--loop", action="store_true", help="restart the file at its end")
    p.add_argument("--rtsp-latency", type=int, default=200)
    return p.parse_args()


def build(a, stats):
    pipe = Gst.Pipeline()
    live = a.source.startswith("rtsp://")
    parse_el = make(a.codec + "parse", "parse")
    tee = make("tee", "tee")
    for el in (parse_el, tee):
        pipe.add(el)
    parse_el.link(tee)

    if live:
        src = make("rtspsrc", "src", location=a.source, latency=a.rtsp_latency, drop_on_latency=True)
        depay = make("rtp" + a.codec + "depay", "depay")
        pipe.add(src)
        pipe.add(depay)
        depay.link(parse_el)

        def on_pad(_, pad):
            if "video" in pad.query_caps(None).to_string():
                pad.link(depay.get_static_pad("sink"))
        src.connect("pad-added", on_pad)
    else:
        src = make("filesrc", "src", location=os.path.abspath(a.source))
        demux = make("qtdemux", "demux")
        pipe.add(src)
        pipe.add(demux)
        src.link(demux)

        def on_pad(_, pad):
            if pad.get_name().startswith("video"):
                pad.link(parse_el.get_static_pad("sink"))
        demux.connect("pad-added", on_pad)

    for i in range(a.copies):
        q = make("queue", "q%d" % i, max_size_buffers=0, max_size_bytes=0, max_size_time=2000000000)
        dec = make("nvv4l2decoder", "dec%d" % i)
        sink = make("fakesink", "sink%d" % i, sync=False)
        for el in (q, dec, sink):
            pipe.add(el)
        tee.link(q)
        q.link(dec)
        dec.link(sink)

        def count(pad, info, idx=i):
            stats.frame(idx)
            return Gst.PadProbeReturn.OK
        sink.get_static_pad("sink").add_probe(Gst.PadProbeType.BUFFER, count)
    return pipe


def main():
    a = parse()
    os.makedirs(a.run_dir, exist_ok=True)
    Gst.init(None)
    stats = StatsLog(os.path.join(a.run_dir, "pipeline.csv"), streams=a.copies)
    pipe = build(a, stats)
    GLib.timeout_add_seconds(1, stats.flush)
    loop_file = a.loop and not a.source.startswith("rtsp://")
    try:
        code = Runner(pipe, a.duration, loop_file).run()
    finally:
        stats.close()
        give_back(a.run_dir)
    sys.exit(code)


if __name__ == "__main__":
    main()
