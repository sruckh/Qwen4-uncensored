IMAGE ?= qwen4-basalt:v0.10.0
PLATFORM := linux/amd64

.PHONY: check build verify-gpu benchmark verify-runpod
check:
	@test -z "$$(gofmt -l *.go)" || { gofmt -l *.go; exit 1; }
	go vet ./...
	go test -race ./...
	ruff check --no-cache tools
	pyright --level error tools
	PYTHONDONTWRITEBYTECODE=1 python3 -m unittest tools.test_verify

build:
	docker build --platform $(PLATFORM) -t $(IMAGE) .

verify-gpu:
	IMAGE=$(IMAGE) python3 tools/verify.py gpu

benchmark:
	IMAGE=$(IMAGE) python3 tools/verify.py benchmark

verify-runpod:
	python3 tools/verify.py runpod
