# Basalt v0.10.0 (a4cfc94f798402d9895a55a68fdd3fafcc6ec429) from its release
# archive, on CUDA 13.0.2: the version that archive is built with, and the lowest
# driver requirement it allows. Every input is pinned by digest or checksum.
FROM golang:1.26.5-alpine@sha256:0178a641fbb4858c5f1b48e34bdaabe0350a330a1b1149aabd498d0699ff5fb2 AS worker-build
ENV CGO_ENABLED=0 GOTOOLCHAIN=local GOPROXY=off
WORKDIR /src
COPY go.mod *.go model.lock.json ./
RUN go build -trimpath -buildvcs=false -ldflags='-s -w' -o /out/qwen-worker .

# Runpod's GitHub builder rejected a version of this file that used ADD --checksum
# and FROM <earlier stage>. Keep to plain instructions and external base images.
FROM nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:6a0e31b59e70890446f2c17356d6efc0d54260090a8c63d6ca7c2ad049db95d2 AS basalt-build
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*
# cuBLAS is the only CUDA library Basalt loads, so the final image takes it alone
# from this 1.6 GB runtime image and stays small for a serverless worker to pull.
RUN mkdir /cublas && cp -a /usr/local/cuda/lib64/libcublas.so.13* /usr/local/cuda/lib64/libcublasLt.so.13* /cublas/
# The venv names its own path, so it is made where the final image keeps it.
WORKDIR /opt/basalt
RUN curl -fsSL --retry 3 -o /tmp/uv.tar.gz https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-unknown-linux-gnu.tar.gz \
    && curl -fsSL --retry 3 -o /tmp/basalt.tar.gz https://github.com/jesdga95/basalt/releases/download/v0.10.0/basalt-v0.10.0-linux-x64.tar.gz \
    && echo "5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9  /tmp/uv.tar.gz" | sha256sum -c - \
    && echo "9770620da927d1cb6e6d3e0a5235f04f3cd12d49457ae837060ded0833251392  /tmp/basalt.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tar.gz -C /usr/local/bin --strip-components=1 \
    && tar -xzf /tmp/basalt.tar.gz --strip-components=1 --no-same-owner \
    && rm -rf docs /tmp/uv.tar.gz /tmp/basalt.tar.gz
RUN UV_PYTHON=/usr/bin/python3 UV_PYTHON_PREFERENCE=only-system UV_PYTHON_DOWNLOADS=never \
    uv sync --frozen --no-cache --link-mode=copy \
    && python3 -m compileall -q -j 0 --invalidation-mode unchecked-hash serve tools .venv/lib

FROM nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=basalt-build /cublas/ /usr/local/cuda/lib64/
RUN echo /usr/local/cuda/lib64 > /etc/ld.so.conf.d/cublas.conf && ldconfig && ldconfig -p | grep -q libcublasLt.so.13
COPY --from=basalt-build /opt/basalt /opt/basalt
COPY --from=worker-build /out/qwen-worker /usr/local/bin/qwen-worker
LABEL org.opencontainers.image.revision=a4cfc94f798402d9895a55a68fdd3fafcc6ec429 \
      org.opencontainers.image.version=v0.10.0
ENV PORT=8080 PORT_HEALTH=8080 HEALTH_CHECK_PATH=/ping MODEL_CACHE=/runpod-volume/models
EXPOSE 8080
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/qwen-worker"]
CMD ["serve"]
