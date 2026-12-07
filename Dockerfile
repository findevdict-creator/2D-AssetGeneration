# Image -> Grease Pencil pipeline + web UI.
#
#   docker build -t gp-pipeline .
#   docker run --rm -p 8000:8000 gp-pipeline            # web UI on http://localhost:8000
#   docker run --rm -v "$PWD:/work" -w /work gp-pipeline python /app/main.py hero.png --png hero_render.png
#
# bpy 5.3.0 wheels exist only for CPython 3.13, hence the base image.
FROM python:3.13-slim-bookworm

# Runtime libraries bpy links against, plus Mesa EGL so EEVEE/Workbench render on the CPU
# with no GPU and no X server.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 libglx-mesa0 libgles2 libopengl0 \
        libx11-6 libxrender1 libxxf86vm1 libxfixes3 libxi6 libxkbcommon0 libsm6 libice6 libxt6 \
        libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    GP_PIPELINE_MODELS=/models/gp_pipeline \
    U2NET_HOME=/models/u2net \
    GP_DATA_DIR=/data/jobs

WORKDIR /app
COPY requirements*.txt ./
# POSE_EXTRAS=1 also installs the optional pose models (RTMW / RTMPose via rtmlib) when the
# pipeline ships requirements-pose.txt; --no-deps keeps the headless OpenCV build.
ARG POSE_EXTRAS=1
RUN pip install -r requirements.txt -r requirements-server.txt \
    && if [ "$POSE_EXTRAS" = "1" ] && [ -f requirements-pose.txt ]; then pip install --no-deps -r requirements-pose.txt; fi

# Bake the models the default options use into the image, so the first job doesn't download
# them and the container works offline: docker/warmup.py runs stages 1-4 once on a drawn
# figure. Only the pipeline modules are copied first, so editing the web UI keeps this layer
# cached. Build with --build-arg PRELOAD_MODELS=0 to skip (models then download on first use).
# The warm-up runs as the runtime user, so caches that live in $HOME (not only /models) are
# where the server will look for them.
RUN useradd --create-home --uid 1000 gp && mkdir -p /data/jobs /models && chown -R gp:gp /data /models
USER gp
ARG PRELOAD_MODELS=1
COPY *.py ./
COPY docker/warmup.py docker/
RUN if [ "$PRELOAD_MODELS" = "1" ]; then python docker/warmup.py; fi

COPY . .

VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')" || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
