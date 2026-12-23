package main

import (
	"slices"
	"strings"
	"testing"
)

func flagValue(args []string, name string) string {
	if i := slices.Index(args, name); i >= 0 && i+1 < len(args) {
		return args[i+1]
	}
	return ""
}

func TestProfileScalesSlotsAndPoolWithTheCard(t *testing.T) {
	for _, x := range []struct {
		name        string
		mib         int
		slots, pool string
	}{
		{"RTX 5090", 32607, "4", "504288"},
		{"RTX PRO 5000", 48935, "4", "full"},
		{"RTX PRO 6000", 97887, "8", "full"},
	} {
		p, err := loadProfile(gpu{Name: x.name, MiB: x.mib})
		if err != nil {
			t.Fatalf("%s: %v", x.name, err)
		}
		args := p.args(lockedModel(), "/models/a.basalt", 8081)
		for flag, want := range map[string]string{
			"--max-context": "252144", "--kv": "int8", "--max-running": x.slots, "--kv-pool": x.pool,
			"--ple-io": "ram", "--drafter": "mtp", "--host": "127.0.0.1", "--health-loading": "503",
			"--vision": "dynamic", "--reasoning-effort": "none", "--answer-room": "0", "serve": "/models/a.basalt",
		} {
			if got := flagValue(args, flag); got != want {
				t.Errorf("%s: %s = %q, want %q", x.name, flag, got, want)
			}
		}
	}
}

func TestProfileRejectsContextThatWouldEvictExperts(t *testing.T) {
	card := gpu{Name: "RTX 5090", MiB: 32607}
	t.Setenv("MAX_CONTEXT", "1048576")
	if _, err := loadProfile(card); err == nil || !strings.Contains(err.Error(), "MAX_CONTEXT") {
		t.Fatalf("accepted a context that does not fit: %v", err)
	}
	t.Setenv("KV_CACHE", "nvfp4")
	if p, err := loadProfile(card); err != nil || p.KVPool != 1048576 {
		t.Fatalf("1M nvfp4 context should fit once: %+v, %v", p, err)
	}
	t.Setenv("KV_CACHE", "q8_0")
	if _, err := loadProfile(card); err == nil {
		t.Fatal("accepted a llama.cpp cache type")
	}
}

func TestParseGPURequiresBlackwellMemoryAndDriver(t *testing.T) {
	for line, problem := range map[string]string{
		"NVIDIA GeForce RTX 5090, 32607, 12.0, 580.95.05":                "",
		"NVIDIA RTX PRO 6000 Blackwell, 97887, 12.0, 595.10":             "",
		"NVIDIA GeForce RTX 4090, 24564, 8.9, 580.95.05":                 "compute capability",
		"NVIDIA B200, 183359, 10.0, 580.95.05":                           "compute capability",
		"NVIDIA GeForce RTX 5080, 16303, 12.0, 580.95.05":                "at least 32 GB",
		"NVIDIA GeForce RTX 5090, 32607, 12.0, 575.57.08":                "too old",
		"NVIDIA GeForce RTX 5090, 32607, 12.0, 580.65.06":                "too old",
		"RTX 5090, 32607, 12.0, 580.95.05\nRTX 5090, 32607, 12.0, 580.9": "one visible",
	} {
		_, err := parseGPU(line)
		if (problem == "") != (err == nil) || (err != nil && !strings.Contains(err.Error(), problem)) {
			t.Errorf("%q: got %v, want %q", line, err, problem)
		}
	}
}
