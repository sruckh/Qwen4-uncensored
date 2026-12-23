package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/exec"
	"strconv"
	"strings"
)

const engine = "/opt/basalt/bin/basalt"
const engineVersion = "v0.10.0"

const (
	defaultContext = 252144
	// Basalt's Linux x64 build targets sm_120 only: RTX 50 and RTX PRO Blackwell.
	// B200/B300 are sm_100 and Ada/Ampere are older; none of them can run it.
	requiredCompute = "12.0"
	minDriver       = "580.95.05"

	bytesPerMiB = 1 << 20
	// Runpod labels capacity in GB; nvidia-smi reports whole MiB.
	minVRAMMiB = (32_000_000_000 + bytesPerMiB - 1) / bytesPerMiB

	// VRAM taken before any conversation, from the --gpu-plan example in Basalt's
	// GPU guide for this architecture: weights 2.73, all experts 18.12, workspace
	// and runtime 0.73, reserve 0.57 GB. Another 3 GB covers the windows of
	// several slots and the allocations of the first requests.
	fixedVRAMBytes = 25_200_000_000
)

// VRAM per context token, by KV format. int8 is the plan's own figure; the other
// two are scaled from Basalt's model guide and rounded up.
var kvBytesPerToken = map[string]int64{"fp16": 24200, "int8": 12100, "nvfp4": 7400}

type gpu struct {
	Name   string
	MiB    int
	Driver string
}

type profile struct {
	Context, Slots             int
	KVPool                     int // tokens of KV held from start, shared by all slots
	KV, PLE, Effort            string
	Spec, MTPWindow, ConvCache int
}

func env(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}

func integer(key string, fallback, min, max int) (int, error) {
	n, err := strconv.Atoi(env(key, strconv.Itoa(fallback)))
	if err != nil || n < min || n > max {
		return 0, fmt.Errorf("%s must be an integer in [%d,%d]", key, min, max)
	}
	return n, nil
}

func oneOf(v string, values ...string) bool {
	for _, value := range values {
		if value == v {
			return true
		}
	}
	return false
}

// loadProfile sizes the slots and the KV pool for the card, so one image serves
// every supported GPU. The pool is held from start: a card that cannot back it
// fails at startup, not in the middle of a long conversation.
func loadProfile(g gpu) (profile, error) {
	for _, old := range []string{"SLOTS", "CONTEXT_PER_SLOT", "CPU_MOE_LAYERS", "BATCH", "UBATCH", "CACHE_K", "CACHE_V", "FLASH_ATTN", "PLE_LAZY", "EXPERT_CACHE_MIB", "MMPROJ_OFFLOAD", "IMAGE_MIN_TOKENS", "IMAGE_MAX_TOKENS", "CPU_THREADS"} {
		if os.Getenv(old) != "" {
			log.Printf("ignoring %s: it configured llama.cpp and has no effect on Basalt", old)
		}
	}
	p := profile{KV: env("KV_CACHE", "int8"), PLE: env("PLE_IO", "ram"), Effort: env("REASONING_EFFORT", "none")}
	perToken, known := kvBytesPerToken[p.KV]
	if !known {
		return p, errors.New("KV_CACHE must be int8, fp16, or nvfp4")
	}
	if !oneOf(p.PLE, "ram", "direct") {
		return p, errors.New("PLE_IO must be ram or direct")
	}
	if !oneOf(p.Effort, "none", "low", "medium", "high", "xhigh") {
		return p, errors.New("REASONING_EFFORT must be none, low, medium, high, or xhigh")
	}
	slots := 4
	if g.MiB >= 80_000 {
		slots = 8
	}
	var err error
	for _, x := range []struct {
		dst                 *int
		key                 string
		fallback, low, high int
	}{
		{&p.Context, "MAX_CONTEXT", defaultContext, 8192, 1048576},
		{&p.Slots, "MAX_RUNNING", slots, 1, 64},
		{&p.Spec, "SPEC", 8, 0, 8},
		{&p.MTPWindow, "MTP_WINDOW", 32768, 0, 1048576},
		{&p.ConvCache, "CONVERSATION_CACHE_MIB", 8192, 0, 262144},
	} {
		if *x.dst, err = integer(x.key, x.fallback, x.low, x.high); err != nil {
			return p, err
		}
	}
	spare := int64(g.MiB)*bytesPerMiB - fixedVRAMBytes
	contexts := int(spare / (perToken * int64(p.Context)))
	if contexts < 1 && os.Getenv("KV_POOL_TOKENS") == "" {
		return p, fmt.Errorf("%s has %d MiB VRAM, too little for a %d-token %s context with every expert on the GPU; lower MAX_CONTEXT, use KV_CACHE=nvfp4, or set KV_POOL_TOKENS to override", g.Name, g.MiB, p.Context, p.KV)
	}
	p.KVPool, err = integer("KV_POOL_TOKENS", min(max(contexts, 1), p.Slots)*p.Context, 8192, p.Slots*p.Context)
	return p, err
}

func (p profile) args(m model, pack string, port int) []string {
	pool := strconv.Itoa(p.KVPool)
	if p.KVPool == p.Slots*p.Context {
		pool = "full"
	}
	return []string{"serve", pack,
		"--alias", m.Alias, "--host", "127.0.0.1", "--port", strconv.Itoa(port), "--gpu", "0",
		"--health-loading", "503", "--totals-file", "none", "--image-remote-only",
		"--max-context", strconv.Itoa(p.Context), "--fit-max-tokens",
		"--kv", p.KV, "--max-running", strconv.Itoa(p.Slots), "--kv-pool", pool,
		"--ple-io", p.PLE,
		// The pack carries the MTP drafter only.
		"--drafter", "mtp", "--spec", strconv.Itoa(p.Spec), "--mtp-window", strconv.Itoa(p.MTPWindow),
		"--conversation-cache-mib", strconv.Itoa(p.ConvCache),
		"--vision", "dynamic", "--media-cache",
		// By default thinking is cut off at about 75% of the output limit to keep
		// room for the answer. Never cut it short.
		"--reasoning-effort", p.Effort, "--answer-room", "0"}
}

func probeGPU(ctx context.Context) (gpu, error) {
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return gpu{}, fmt.Errorf("cannot query NVIDIA GPU (requires the container GPU runtime): %w", err)
	}
	line := strings.TrimSpace(string(out))
	log.Printf("GPU probe: %q engine=basalt %s", line, engineVersion)
	return parseGPU(line)
}

func parseGPU(line string) (gpu, error) {
	fields := strings.Split(line, ",")
	if strings.Contains(line, "\n") || len(fields) != 4 {
		return gpu{}, errors.New("expected one visible NVIDIA GPU with name, memory, compute capability, and driver")
	}
	for i := range fields {
		fields[i] = strings.TrimSpace(fields[i])
	}
	mib, err := strconv.Atoi(fields[1])
	if err != nil {
		return gpu{}, fmt.Errorf("NVIDIA GPU %q did not report memory.total in MiB: %w", fields[0], err)
	}
	if fields[2] != requiredCompute {
		return gpu{}, fmt.Errorf("NVIDIA GPU %q has compute capability %s; Basalt needs %s (RTX 50 or RTX PRO Blackwell)", fields[0], fields[2], requiredCompute)
	}
	if mib < minVRAMMiB {
		return gpu{}, fmt.Errorf("NVIDIA GPU %q reports %d MiB VRAM; need at least 32 GB (%d MiB)", fields[0], mib, minVRAMMiB)
	}
	if olderVersion(fields[3], minDriver) {
		return gpu{}, fmt.Errorf("NVIDIA driver %s is too old; Basalt needs %s or newer (allow only CUDA 13.0+ hosts)", fields[3], minDriver)
	}
	return gpu{Name: fields[0], MiB: mib, Driver: fields[3]}, nil
}

func olderVersion(have, want string) bool {
	a, b := strings.Split(have, "."), strings.Split(want, ".")
	for i := range b {
		if i >= len(a) {
			return true
		}
		x, errX := strconv.Atoi(a[i])
		y, _ := strconv.Atoi(b[i])
		if errX != nil {
			return true
		}
		if x != y {
			return x < y
		}
	}
	return false
}
