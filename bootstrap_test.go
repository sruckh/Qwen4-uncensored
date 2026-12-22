package main

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
)

func bootstrapFixture() (model, map[string]string) {
	m, blobs := fixtureModel()
	m.Repo = "TestOrg/Test-Pack"
	m.Revision = strings.Repeat("a", 40)
	return m, blobs
}

func fakeSnapshot(t *testing.T, hub string, rev string, m model, blobs map[string]string) string {
	t.Helper()
	repo := filepath.Join(hub, "models--"+strings.ReplaceAll(m.Repo, "/", "--"))
	dir := filepath.Join(repo, "snapshots", rev)
	for _, p := range []string{dir, filepath.Join(repo, "blobs")} {
		if err := os.MkdirAll(p, 0755); err != nil {
			t.Fatal(err)
		}
	}
	for name, content := range blobs {
		digest := fmt.Sprintf("%x", sha256.Sum256([]byte(content)))
		if err := os.WriteFile(filepath.Join(repo, "blobs", digest), []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
		if err := os.Symlink(filepath.Join("..", "..", "blobs", digest), filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func receiptFile(t *testing.T, root string) string {
	t.Helper()
	paths, err := filepath.Glob(filepath.Join(root, "runpod-*.json"))
	if err != nil || len(paths) != 1 {
		t.Fatalf("expected one managed-cache receipt, got %v, %v", paths, err)
	}
	return paths[0]
}

func TestBootstrapPrefersRunpodCacheAndReusesReceipt(t *testing.T) {
	ctx := context.Background()
	m, blobs := bootstrapFixture()
	hub, local, state := t.TempDir(), t.TempDir(), t.TempDir()
	if _, err := stageModel(ctx, local, m, func(s shard) (io.ReadCloser, error) {
		return io.NopCloser(strings.NewReader(blobs[s.Name])), nil
	}); err != nil {
		t.Fatal(err)
	}
	snapshot := fakeSnapshot(t, hub, m.Revision, m, blobs)
	cfg := bootstrapConfig{hubRoot: hub, cacheRoot: local, stateRoot: state, fetch: func(s shard) (io.ReadCloser, error) {
		t.Fatalf("unexpected download of %s", s.Name)
		return nil, nil
	}}
	want := filepath.Join(snapshot, m.Shards[0].Name)
	got, err := resolveModel(ctx, m, cfg)
	if err != nil || got != want {
		t.Fatalf("did not pick the managed snapshot: %q, %v", got, err)
	}
	marker := receiptFile(t, state)
	before, err := os.Stat(marker)
	if err != nil {
		t.Fatal(err)
	}
	got, err = resolveModel(ctx, m, cfg)
	if err != nil || got != want {
		t.Fatalf("warm start: %q, %v", got, err)
	}
	after, err := os.Stat(marker)
	if err != nil || !os.SameFile(before, after) {
		t.Fatalf("warm start replaced its verification receipt: %v", err)
	}
}

func TestManagedReceiptCannotHideModifiedOrMissingFiles(t *testing.T) {
	ctx := context.Background()
	m, blobs := bootstrapFixture()
	hub, state := t.TempDir(), t.TempDir()
	snapshot := fakeSnapshot(t, hub, m.Revision, m, blobs)
	first, err := managedBundle(ctx, hub, state, m)
	if err != nil {
		t.Fatal(err)
	}
	_ = receiptFile(t, state)
	second := filepath.Join(filepath.Dir(first), m.Shards[1].Name)
	info, err := os.Stat(second)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(second, []byte(strings.Repeat("x", int(info.Size()))), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(second, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if _, err := managedBundle(ctx, hub, state, m); err == nil || !strings.Contains(err.Error(), "SHA-256 mismatch") {
		t.Fatalf("stale receipt accepted same-size corruption: %v", err)
	}
	if err := os.Remove(filepath.Join(snapshot, m.Shards[1].Name)); err != nil {
		t.Fatal(err)
	}
	if _, err := managedBundle(ctx, hub, state, m); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("stale receipt accepted missing file: %v", err)
	}
}

func TestManagedSnapshotRefAndUnavailableWritableState(t *testing.T) {
	m, blobs := bootstrapFixture()
	hub, state := t.TempDir(), filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(state, []byte("read-only scenario"), 0644); err != nil {
		t.Fatal(err)
	}
	fakeSnapshot(t, hub, strings.Repeat("b", 40), m, blobs)
	ref := strings.Repeat("c", 40)
	snapshot := fakeSnapshot(t, hub, ref, m, blobs)
	repo := filepath.Dir(filepath.Dir(snapshot))
	if err := os.MkdirAll(filepath.Join(repo, "refs"), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "refs", "main"), []byte(ref+"\n"), 0644); err != nil {
		t.Fatal(err)
	}
	got, err := managedBundle(context.Background(), hub, state, m)
	if err != nil || filepath.Dir(got) != snapshot {
		t.Fatalf("should use identical bytes from cached main even without writable state: %q, %v", got, err)
	}
}

func TestManagedSnapshotRejectsBlobOutsideHub(t *testing.T) {
	m, blobs := bootstrapFixture()
	hub, outside := t.TempDir(), t.TempDir()
	snapshot := fakeSnapshot(t, hub, m.Revision, m, blobs)
	target := filepath.Join(snapshot, m.Shards[1].Name)
	if err := os.Remove(target); err != nil {
		t.Fatal(err)
	}
	outsideFile := filepath.Join(outside, m.Shards[1].Name)
	if err := os.WriteFile(outsideFile, []byte(blobs[m.Shards[1].Name]), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outsideFile, target); err != nil {
		t.Fatal(err)
	}
	if _, err := managedBundle(context.Background(), hub, "", m); err == nil || !strings.Contains(err.Error(), "outside HF_HUB_CACHE") {
		t.Fatalf("accepted blob outside managed cache: %v", err)
	}
}

func TestBootstrapDownloadIsOptInAndSourceCacheIsPreferred(t *testing.T) {
	ctx := context.Background()
	m, blobs := bootstrapFixture()
	cfg := bootstrapConfig{hubRoot: t.TempDir(), cacheRoot: t.TempDir(), sourceRoot: t.TempDir()}
	if _, err := resolveModel(ctx, m, cfg); err == nil || !strings.Contains(err.Error(), "MODEL_AUTO_STAGE=1") {
		t.Fatalf("missing cache should fail without automatic downloads: %v", err)
	}
	open := func(s shard) (io.ReadCloser, error) { return io.NopCloser(strings.NewReader(blobs[s.Name])), nil }
	if _, err := stageModel(ctx, cfg.sourceRoot, m, open); err != nil {
		t.Fatal(err)
	}
	cfg.fetch = func(s shard) (io.ReadCloser, error) {
		t.Fatalf("downloaded %s despite a verified source cache", s.Name)
		return nil, nil
	}
	path, err := resolveModel(ctx, m, cfg)
	if err != nil || path != filepath.Join(cfg.cacheRoot, m.Revision, m.Shards[0].Name) {
		t.Fatalf("expected a copy in MODEL_CACHE: %q, %v", path, err)
	}
	cfg.fetch, cfg.sourceRoot = nil, ""
	if got, err := resolveModel(ctx, m, cfg); err != nil || got != path {
		t.Fatalf("could not start from the staged receipt: %q, %v", got, err)
	}
	cfg.cacheRoot, cfg.fetch = t.TempDir(), open
	if _, err := resolveModel(ctx, m, cfg); err != nil {
		t.Fatalf("opt-in download: %v", err)
	}
}

func TestBootstrapConcurrentWorkersDownloadEachFileOnce(t *testing.T) {
	ctx := context.Background()
	m, blobs := bootstrapFixture()
	var requests atomic.Int32
	cfg := bootstrapConfig{hubRoot: t.TempDir(), cacheRoot: t.TempDir(), fetch: func(s shard) (io.ReadCloser, error) {
		requests.Add(1)
		return io.NopCloser(strings.NewReader(blobs[s.Name])), nil
	}}
	result := make(chan error, 2)
	for range 2 {
		go func() {
			_, err := resolveModel(ctx, m, cfg)
			result <- err
		}()
	}
	for range 2 {
		if err := <-result; err != nil {
			t.Fatal(err)
		}
	}
	if requests.Load() != 2 {
		t.Fatalf("expected one fetch for each artifact, got %d", requests.Load())
	}
}
