package main

import (
	"context"
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

//go:embed model.lock.json
var modelLock []byte

type shard struct {
	Name   string `json:"name"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

type model struct {
	Repo      string  `json:"repo"`
	Revision  string  `json:"revision"`
	Alias     string  `json:"alias"`
	Shards    []shard `json:"shards"`
	Projector shard   `json:"projector"`
}

func lockedModel() model {
	var m model
	if err := json.Unmarshal(modelLock, &m); err != nil {
		panic(err)
	}
	return m
}

type fileStamp struct {
	Name  string `json:"name"`
	Bytes int64  `json:"bytes"`
	MTime int64  `json:"mtime_unix_ns"`
}

type receipt struct {
	Revision string      `json:"revision"`
	Shards   []shard     `json:"verified_shards"`
	Files    []fileStamp `json:"files"`
}

func inspectShard(path string, s shard) (fileStamp, error) {
	f, err := os.Lstat(path)
	if err != nil {
		return fileStamp{}, err
	}
	if !f.Mode().IsRegular() || f.Size() != s.Bytes {
		return fileStamp{}, fmt.Errorf("%s: expected a regular file of %d bytes", s.Name, s.Bytes)
	}
	return fileStamp{s.Name, f.Size(), f.ModTime().UnixNano()}, nil
}

// The receipt is a fast path for a trusted, immutable cache, not authentication
// of the filesystem. verify-model always rehashes both files.
func cachedModel(root string, m model) (string, error) {
	dir := filepath.Join(root, m.Revision)
	p := filepath.Join(dir, "verified.json")
	info, err := os.Lstat(p)
	if err != nil {
		return "", err
	}
	if !info.Mode().IsRegular() || info.Size() > 8192 {
		return "", errors.New("invalid model receipt")
	}
	data, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	var r receipt
	if err := json.Unmarshal(data, &r); err != nil {
		return "", fmt.Errorf("decode model receipt: %w", err)
	}
	if r.Revision != m.Revision || len(r.Files) != len(m.Shards) || len(r.Shards) != len(m.Shards) {
		return "", errors.New("receipt does not match the model lock")
	}
	for i, s := range m.Shards {
		stamp, err := inspectShard(filepath.Join(dir, s.Name), s)
		if err != nil {
			return "", err
		}
		if stamp != r.Files[i] || s != r.Shards[i] {
			return "", fmt.Errorf("%s changed since verification", s.Name)
		}
	}
	return filepath.Join(dir, m.Shards[0].Name), nil
}

func hashShard(ctx context.Context, src io.Reader, dest io.Writer, s shard) error {
	h := sha256.New()
	n, err := io.Copy(io.MultiWriter(dest, h), io.LimitReader(contextReader{ctx, src}, s.Bytes+1))
	if err != nil {
		return err
	}
	if n != s.Bytes || hex.EncodeToString(h.Sum(nil)) != s.SHA256 {
		return fmt.Errorf("%s: size or SHA-256 mismatch (read %d, expected %d bytes)", s.Name, n, s.Bytes)
	}
	return nil
}

type contextReader struct {
	ctx    context.Context
	reader io.Reader
}

func (r contextReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.reader.Read(p)
}

func verifyModel(ctx context.Context, root string, m model) error {
	first, err := cachedModel(root, m)
	if err != nil {
		return err
	}
	for _, s := range m.Shards {
		f, err := os.Open(filepath.Join(filepath.Dir(first), s.Name))
		if err != nil {
			return err
		}
		err = hashShard(ctx, f, io.Discard, s)
		closeErr := f.Close()
		if err != nil {
			return err
		}
		if closeErr != nil {
			return closeErr
		}
	}
	return nil
}

func lockCache(ctx context.Context, root string) (*os.File, error) {
	f, err := os.OpenFile(filepath.Join(root, ".stage.lock"), os.O_CREATE|os.O_RDWR, 0660)
	if err != nil {
		return nil, err
	}
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return f, nil
		}
		if !errors.Is(err, syscall.EWOULDBLOCK) {
			f.Close()
			return nil, err
		}
		select {
		case <-ctx.Done():
			f.Close()
			return nil, ctx.Err()
		case <-ticker.C:
		}
	}
}

// Stage under the destination filesystem and promote the whole verified revision
// atomically. Never overwrite an existing revision with an invalid receipt.
func stageModel(ctx context.Context, root string, m model, open func(shard) (io.ReadCloser, error)) (string, error) {
	if p, err := cachedModel(root, m); err == nil {
		return p, nil
	}
	if err := os.MkdirAll(root, 0755); err != nil {
		return "", err
	}
	lock, err := lockCache(ctx, root)
	if err != nil {
		return "", err
	}
	defer lock.Close()
	dest := filepath.Join(root, m.Revision)
	if _, err := os.Lstat(dest); err == nil {
		return cachedModel(root, m)
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	if err := stagingSpace(root, m.Shards); err != nil {
		return "", err
	}
	tmp, err := os.MkdirTemp(root, ".incoming-")
	if err != nil {
		return "", err
	}
	defer os.RemoveAll(tmp)
	if err := os.Chmod(tmp, 0755); err != nil {
		return "", err
	}
	r := receipt{Revision: m.Revision, Shards: m.Shards}
	for _, s := range m.Shards {
		path := filepath.Join(tmp, s.Name)
		if err := stageShard(ctx, path, s, open); err != nil {
			return "", fmt.Errorf("stage %s: %w", s.Name, err)
		}
		stamp, err := inspectShard(path, s)
		if err != nil {
			return "", err
		}
		r.Files = append(r.Files, stamp)
	}
	data, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(filepath.Join(tmp, "verified.json"), append(data, '\n'), 0444); err != nil {
		return "", err
	}
	if err := os.Rename(tmp, dest); err != nil {
		return "", err
	}
	return cachedModel(root, m)
}

// Check free space under the existing staging lock so a worker waiting for
// another download does not mistake that worker's temporary files for a miss.
func stagingSpace(root string, files []shard) error {
	var fs syscall.Statfs_t
	if err := syscall.Statfs(root, &fs); err != nil {
		return err
	}
	var need uint64
	for _, s := range files {
		need += uint64(s.Bytes)
	}
	if free := fs.Bavail * uint64(fs.Bsize); free < need {
		return fmt.Errorf("cache %s has %d bytes available; this entry needs %d before it can be staged", root, free, need)
	}
	return nil
}

func stageShard(ctx context.Context, path string, s shard, open func(shard) (io.ReadCloser, error)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	input, err := open(s)
	if err != nil {
		return err
	}
	defer input.Close()
	output, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0444)
	if err != nil {
		return err
	}
	err = hashShard(ctx, input, output, s)
	if err == nil {
		err = output.Sync()
	}
	closeErr := output.Close()
	if err != nil {
		return err
	}
	return closeErr
}

func stageSource(ctx context.Context, m model, sourceDir string) func(shard) (io.ReadCloser, error) {
	// The pinned public repo needs no credentials. A generous total timeout
	// bounds slow or stalled large-file downloads.
	client := &http.Client{Timeout: 2 * time.Hour}
	return func(s shard) (io.ReadCloser, error) {
		if sourceDir != "" {
			return os.Open(filepath.Join(sourceDir, s.Name))
		}
		url := "https://huggingface.co/" + m.Repo + "/resolve/" + m.Revision + "/" + s.Name
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return nil, err
		}
		resp, err := client.Do(req)
		if err != nil {
			return nil, errors.New("model download failed (check DNS, TLS and connectivity to Hugging Face)")
		}
		if resp.StatusCode != http.StatusOK || (resp.ContentLength >= 0 && resp.ContentLength != s.Bytes) {
			resp.Body.Close()
			return nil, fmt.Errorf("HTTP %d or unexpected content length (%d)", resp.StatusCode, resp.ContentLength)
		}
		return resp.Body, nil
	}
}
