FROM python:3.12-slim-trixie AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"
COPY requirements*.txt /requirements/
COPY fix_nvidia_wheel_tag.py /requirements/fix_nvidia_wheel_tag.py
RUN pip install --upgrade pip \
    && pip install -r /requirements/requirements-torch.txt \
    && sed '/^--/d' /requirements/requirements-torch.txt > /requirements/torch-constraints.txt \
    && pip install --upgrade -c /requirements/torch-constraints.txt \
        filelock setuptools MarkupSafe jinja2 \
    && pip install -c /requirements/torch-constraints.txt -r /requirements/requirements.txt \
        -r /requirements/requirements-language.txt \
    && python /requirements/fix_nvidia_wheel_tag.py \
    && pip check \
    && pip install --target /testdeps -r /requirements/requirements-test.txt \
    && pip uninstall -y pip

FROM python:3.12-slim-trixie AS runtime
RUN DEBIAN_FRONTEND=noninteractive apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y --no-install-recommends \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libgomp1 lame tini \
    && rm -rf /var/lib/apt/lists/* \
        /usr/local/lib/python3.12/site-packages/pip* \
        /usr/local/bin/pip* \
        /usr/local/lib/python3.12/ensurepip \
    && groupadd --gid 1000 kokoro \
    && useradd --uid 1000 --gid 1000 --create-home kokoro \
    && mkdir -p /models/kokoro
COPY --from=builder /opt/venv /opt/venv
COPY server.py /app/server.py
COPY runtime_policy.py /app/runtime_policy.py
COPY LICENSE NOTICE /usr/local/share/licenses/docker-kokoro/
LABEL org.opencontainers.image.source="https://github.com/UnitVectorY-Labs/docker-kokoro" \
      org.opencontainers.image.title="Kokoro-82M CUDA speech API" \
      org.opencontainers.image.licenses="Apache-2.0"
ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HOME=/home/kokoro XDG_CACHE_HOME=/tmp/cache NUMBA_CACHE_DIR=/tmp/numba \
    HF_HOME=/tmp/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false \
    MODEL_DIR=/models/kokoro \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
ENV TORCH_PYTHON_NATIVE_USER_GRAPH_ORDER_FN=runtime_policy.aten_cuda_only
WORKDIR /app
USER 1000:1000
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=5m --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=4)"]
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--limit-concurrency", "16", "--timeout-keep-alive", "5"]

# These tests execute in the actual runtime on CPU-only GitHub runners.
# No Kokoro weights/voices are downloaded, and no GPU validation is claimed.
FROM runtime AS test
COPY --from=builder /testdeps /testdeps
COPY tests /app/tests
ENV PYTHONPATH=/testdeps:/app
RUN ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider", "/app/tests"]
RUN ["python", "-c", "from pathlib import Path; Path('/tmp/cpu-tests-passed').touch()"]

FROM runtime AS final
COPY --from=test /tmp/cpu-tests-passed /usr/local/share/kokoro-cpu-tests-passed
