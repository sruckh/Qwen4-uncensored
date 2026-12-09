package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

type modelPaths struct {
	Weights   string
	Projector string
}

// Keep the projector in its own atomic cache entry. A cache created by the
// text-only worker can be upgraded without moving or redownloading the shards.
func projectorRoot(root string) string { return filepath.Join(root, ".vision") }

func projectorSpec(m model) (model, error) {
	if m.Projector.Name == "" {
		return model{}, errors.New("model lock has no vision projector")
	}
	return model{Repo: m.Repo, Revision: m.Revision, Shards: []shard{m.Projector}}, nil
}

func cachedBundle(root string, m model) (modelPaths, error) {
	weights, err := cachedModel(root, m)
	if err != nil {
		return modelPaths{}, err
	}
	vision, err := projectorSpec(m)
	if err != nil {
		return modelPaths{}, err
	}
	projector, err := cachedModel(projectorRoot(root), vision)
	if err != nil {
		return modelPaths{}, fmt.Errorf("vision projector: %w", err)
	}
	return modelPaths{Weights: weights, Projector: projector}, nil
}

func stageBundle(ctx context.Context, root string, m model, open func(shard) (io.ReadCloser, error)) (modelPaths, error) {
	vision, err := projectorSpec(m)
	if err != nil {
		return modelPaths{}, err
	}
	weights, err := stageModel(ctx, root, m, open)
	if err != nil {
		return modelPaths{}, err
	}
	projector, err := stageModel(ctx, projectorRoot(root), vision, open)
	if err != nil {
		return modelPaths{}, fmt.Errorf("stage vision projector: %w", err)
	}
	return modelPaths{Weights: weights, Projector: projector}, nil
}

func stageBundleFromCache(ctx context.Context, root, source string, m model) (modelPaths, error) {
	paths, err := cachedBundle(source, m)
	if err != nil {
		return modelPaths{}, fmt.Errorf("source model cache: %w", err)
	}
	return stageBundle(ctx, root, m, func(s shard) (io.ReadCloser, error) {
		if s == m.Projector {
			return os.Open(paths.Projector)
		}
		return os.Open(filepath.Join(filepath.Dir(paths.Weights), s.Name))
	})
}

func verifyBundle(ctx context.Context, root string, m model) error {
	vision, err := projectorSpec(m)
	if err != nil {
		return err
	}
	if err := verifyModel(ctx, root, m); err != nil {
		return err
	}
	if err := verifyModel(ctx, projectorRoot(root), vision); err != nil {
		return fmt.Errorf("verify vision projector: %w", err)
	}
	return nil
}
