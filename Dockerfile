# Both stages are immutable. The server image metadata identifies v1.1.1 at
# 1579b02545274244eb159d204218d8dfab37baf0, with CUDA 12.8.1.
FROM golang:1.26.5-alpine@sha256:0178a641fbb4858c5f1b48e34bdaabe0350a330a1b1149aabd498d0699ff5fb2 AS worker-build
ENV CGO_ENABLED=0 GOTOOLCHAIN=local GOPROXY=off
WORKDIR /src
COPY go.mod *.go model.lock.json ./
RUN go build -trimpath -buildvcs=false -ldflags='-s -w' -o /out/qwen-worker .

FROM ghcr.io/ggml-org/llama.cpp:server-cuda-v1.1.1@sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620
RUN /app/llama-server --version
COPY --from=worker-build /out/qwen-worker /usr/local/bin/qwen-worker
ENV PORT=8080 PORT_HEALTH=8080 HEALTH_CHECK_PATH=/ping MODEL_CACHE=/runpod-volume/models
EXPOSE 8080
USER 10001:10001
ENTRYPOINT ["/usr/local/bin/qwen-worker"]
CMD ["serve"]
