#!/usr/bin/env bash
# scripts/test_camera.sh start videos/clip.mp4   |   scripts/test_camera.sh stop
set -e
cd "$(dirname "$0")/.."
mkdir -p runs

if [ "$1" = "start" ]; then
    docker run -d --rm --name pnb_mediamtx --network host bluenviron/mediamtx:latest
    sleep 2
    nohup ffmpeg -hide_banner -loglevel error -re -stream_loop -1 -i "$2" -c copy -an \
        -f rtsp rtsp://127.0.0.1:8554/cam > runs/test_camera.log 2>&1 &
    echo $! > runs/test_camera.pid
    echo "test camera: rtsp://127.0.0.1:8554/cam"
elif [ "$1" = "stop" ]; then
    kill "$(cat runs/test_camera.pid)" 2>/dev/null || true
    rm -f runs/test_camera.pid
    docker stop pnb_mediamtx 2>/dev/null || true
    echo "test camera stopped"
else
    echo "usage: scripts/test_camera.sh start <video> | stop"
fi
