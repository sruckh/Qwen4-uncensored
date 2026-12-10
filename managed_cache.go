package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"syscall"
)

// Include file identity and change time: a stale receipt cannot bless a replaced
// blob, even with its original size and modification time restored.
type managedStamp struct {
	fileStamp
	Target     string
	Device     uint64
	Inode      uint64
	ChangeTime syscall.Timespec
}

func managedBundle(ctx context.Context, hubRoot, stateRoot string, m model) (modelPaths, error) {
	if len(m.Shards) == 0 || m.Projector.Name == "" {
		return modelPaths{}, errors.New("model lock is missing weights or projector")
	}
	hub, err := filepath.EvalSymlinks(hubRoot)
	if err != nil {
		return modelPaths{}, err
	}
	hub, err = filepath.Abs(hub)
	if err != nil {
		return modelPaths{}, err
	}
	repo := filepath.Join(hub, "models--"+strings.ReplaceAll(m.Repo, "/", "--"))
	snapshots, err := os.ReadDir(filepath.Join(repo, "snapshots"))
	if err != nil {
		return modelPaths{}, err
	}
	candidates := []string{m.Revision, managedMainRef(repo)}
	for _, entry := range snapshots {
		if entry.IsDir() || entry.Type()&os.ModeSymlink != 0 {
			candidates = append(candidates, entry.Name())
		}
	}
	files := append(append([]shard(nil), m.Shards...), m.Projector)
	seen := make(map[string]bool)
	var missing, mismatch error
	for _, rev := range candidates {
		if err := ctx.Err(); err != nil {
			return modelPaths{}, err
		}
		if !isSnapshotHash(rev) || seen[rev] {
			continue
		}
		seen[rev] = true
		dir := filepath.Join(repo, "snapshots", rev)
		stamps, err := inspectManaged(hub, dir, files)
		if err != nil {
			if missing == nil || errors.Is(missing, os.ErrNotExist) {
				missing = err
			}
			continue
		}
		if err := verifyManaged(ctx, hub, dir, stateRoot, files, stamps); err != nil {
			mismatch = err
			continue
		}
		log.Printf("bootstrap: using Runpod managed snapshot %s in place", rev)
		// Keep the snapshot names and directory: llama.cpp discovers GGUF splits
		// beside shard 1, whereas the blob names are content digests.
		return modelPaths{Weights: filepath.Join(dir, m.Shards[0].Name), Projector: filepath.Join(dir, m.Projector.Name)}, nil
	}
	if err := ctx.Err(); err != nil {
		return modelPaths{}, err
	}
	if mismatch != nil {
		return modelPaths{}, fmt.Errorf("no matching snapshot for %s: %w", m.Repo, mismatch)
	}
	if missing != nil {
		return modelPaths{}, fmt.Errorf("no complete snapshot for %s: %w", m.Repo, missing)
	}
	return modelPaths{}, fmt.Errorf("no cached snapshots for %s", m.Repo)
}

func isSnapshotHash(s string) bool {
	if len(s) != 40 || s != strings.ToLower(s) {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}

func managedMainRef(repo string) string {
	path := filepath.Join(repo, "refs", "main")
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() > 64 {
		return ""
	}
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, 64))
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(b))
}

func inspectManaged(hub, dir string, files []shard) ([]managedStamp, error) {
	stamps := make([]managedStamp, 0, len(files))
	for _, s := range files {
		target, err := filepath.EvalSymlinks(filepath.Join(dir, s.Name))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", s.Name, err)
		}
		rel, err := filepath.Rel(hub, target)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, fmt.Errorf("%s resolves outside HF_HUB_CACHE", s.Name)
		}
		stamp, err := os.Stat(target)
		if err != nil {
			return nil, err
		}
		if !stamp.Mode().IsRegular() || stamp.Size() != s.Bytes {
			return nil, fmt.Errorf("%s: expected a regular cached file of %d bytes", s.Name, s.Bytes)
		}
		stat, ok := stamp.Sys().(*syscall.Stat_t)
		if !ok {
			return nil, fmt.Errorf("%s: cannot identify cached file", s.Name)
		}
		stamps = append(stamps, managedStamp{
			fileStamp: fileStamp{s.Name, stamp.Size(), stamp.ModTime().UnixNano()},
			Target:    target, Device: stat.Dev, Inode: stat.Ino, ChangeTime: stat.Ctim,
		})
	}
	return stamps, nil
}

func managedReceipt(dir string, files []shard, stamps []managedStamp) ([]byte, error) {
	return json.Marshal(struct {
		Version  int            `json:"version"`
		Snapshot string         `json:"snapshot"`
		Shards   []shard        `json:"shards"`
		Files    []managedStamp `json:"files"`
	}{1, dir, files, stamps})
}

func verifyManaged(ctx context.Context, hub, dir, stateRoot string, files []shard, stamps []managedStamp) error {
	data, err := managedReceipt(dir, files, stamps)
	if err != nil {
		return err
	}
	key := sha256.Sum256(data)
	path := filepath.Join(stateRoot, fmt.Sprintf("runpod-%x.json", key))
	if stateRoot != "" && hasReceipt(path, data) {
		log.Print("bootstrap: Runpod snapshot verification receipt matched")
		return nil
	}
	var lock *os.File
	if stateRoot != "" {
		if err = os.MkdirAll(stateRoot, 0755); err == nil {
			lock, err = lockCache(ctx, stateRoot)
		}
		if err != nil {
			log.Printf("bootstrap: cannot persist managed-cache receipt (will reverify later): %v", err)
		} else {
			defer lock.Close()
			if hasReceipt(path, data) {
				fresh, err := inspectManaged(hub, dir, files)
				if err != nil {
					return err
				}
				if !sameManagedStamps(stamps, fresh) {
					return errors.New("cached snapshot changed while waiting for verification")
				}
				log.Print("bootstrap: Runpod snapshot verification receipt matched")
				return nil
			}
		}
	}
	for i, s := range files {
		if err := ctx.Err(); err != nil {
			return err
		}
		log.Printf("bootstrap: verifying cached %s (%d bytes)", s.Name, s.Bytes)
		f, err := os.Open(stamps[i].Target)
		if err != nil {
			return err
		}
		err = hashShard(ctx, f, io.Discard, s)
		closeErr := f.Close()
		if err != nil || closeErr != nil {
			return errors.Join(err, closeErr)
		}
	}
	fresh, err := inspectManaged(hub, dir, files)
	if err != nil {
		return err
	}
	if !sameManagedStamps(stamps, fresh) {
		return errors.New("cached snapshot changed during verification")
	}
	if lock != nil {
		if err := writeManagedReceipt(path, data); err != nil {
			log.Printf("bootstrap: verified Runpod snapshot but could not save receipt: %v", err)
		} else {
			log.Print("bootstrap: saved Runpod snapshot verification receipt")
		}
	}
	return nil
}

func sameManagedStamps(a, b []managedStamp) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func hasReceipt(path string, want []byte) bool {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() != int64(len(want)) {
		return false
	}
	data, err := os.ReadFile(path)
	return err == nil && bytes.Equal(data, want)
}

func writeManagedReceipt(path string, data []byte) error {
	f, err := os.CreateTemp(filepath.Dir(path), ".verify-")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	_, writeErr := f.Write(data)
	syncErr := f.Sync()
	closeErr := f.Close()
	if err := errors.Join(writeErr, syncErr, closeErr); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
