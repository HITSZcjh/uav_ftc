# uav_ftc -- learning-based passive fault-tolerant control of a quadrotor with rotor failure
# (IROS 2025). Runs the released ONNX policy in the bundled Python quadrotor simulator.
#
# Build:  docker build -t uav_ftc .
# Run the headless validation demo (CPU only; prints "[demo] RESULT: PASS|FAIL"):
#         docker run --rm uav_ftc
# Keep the figures / trajectory CSV on the host:
#         mkdir -p out && docker run --rm -v "$PWD/out:/out" -e DEMO_OUTPUT_DIR=/out uav_ftc
# Upstream script with the interactive matplotlib windows (Linux host with X11):
#         xhost +local:docker
#         docker run --rm -e DISPLAY=$DISPLAY -e MPLBACKEND=TkAgg -v /tmp/.X11-unix:/tmp/.X11-unix \
#             uav_ftc python validation/main.py

FROM python:3.8-slim

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

# Versions listed in the README (tested on Python 3.8)
RUN pip install numpy==1.24.4 matplotlib==3.7.4 onnx==1.17.0 onnxruntime==1.16.3

WORKDIR /uav_ftc
COPY validation/*.py validation/validation.onnx validation/
COPY docker/ docker/

RUN useradd --create-home --uid 1000 demo
USER demo

CMD ["python", "docker/run_demo.py"]
