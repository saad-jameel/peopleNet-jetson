# docker build -t pnb-ds:6.0.1 docker/
FROM nvcr.io/nvidia/deepstream-l4t:6.0.1-samples

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-gi python3-gst-1.0 gir1.2-gst-rtsp-server-1.0 \
        gstreamer1.0-rtsp python3-pip python3-numpy python3-scipy libpython3.6 wget \
    && rm -rf /var/lib/apt/lists/*

RUN wget -q https://github.com/NVIDIA-AI-IOT/deepstream_python_apps/releases/download/v1.1.1/pyds-1.1.1-py3-none-linux_aarch64.whl \
    && pip3 install --no-deps pyds-1.1.1-py3-none-linux_aarch64.whl \
    && rm pyds-1.1.1-py3-none-linux_aarch64.whl

WORKDIR /work
