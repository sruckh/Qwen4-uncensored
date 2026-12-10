package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
)

const defaultHFHubCache = "/runpod-volume/huggingface-cache/hub"

type bootstrapConfig struct {
	cacheRoot, hubRoot, stateRoot, sourceRoot string
	fetch                                     func(shard) (io.ReadCloser, error)
}

func resolveModel(ctx context.Context, m model, cfg bootstrapConfig) (modelPaths, error) {
	paths, managedErr := managedBundle(ctx, cfg.hubRoot, cfg.stateRoot, m)
	if managedErr == nil {
		return paths, nil
	}
	if err := ctx.Err(); err != nil {
		return modelPaths{}, err
	}
	log.Printf("bootstrap: Runpod managed cache unavailable: %v", managedErr)

	paths, err := cachedBundle(cfg.cacheRoot, m)
	if err == nil {
		log.Print("bootstrap: using verified MODEL_CACHE")
		return paths, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return modelPaths{}, fmt.Errorf("MODEL_CACHE is invalid; use a new cache directory or repair the existing cache: %w", err)
	}
	if cfg.sourceRoot != "" {
		log.Print("bootstrap: staging from verified MODEL_SOURCE_CACHE")
		paths, sourceErr := stageBundleFromCache(ctx, cfg.cacheRoot, cfg.sourceRoot, m)
		if sourceErr == nil || !errors.Is(sourceErr, os.ErrNotExist) {
			return paths, sourceErr
		}
		log.Printf("bootstrap: MODEL_SOURCE_CACHE is incomplete: %v", sourceErr)
		err = sourceErr
	}
	if cfg.fetch == nil {
		return modelPaths{}, fmt.Errorf("no verified model (managed: %v; local: %w); check Runpod's Model field and HF_HUB_CACHE, pre-stage MODEL_CACHE, or set MODEL_AUTO_STAGE=1 with writable persistent storage", managedErr, err)
	}

	log.Print("bootstrap: automatic staging enabled; downloading only missing pinned files")
	paths, err = stageBundle(ctx, cfg.cacheRoot, m, func(s shard) (io.ReadCloser, error) {
		log.Printf("bootstrap: downloading %s (%d bytes)", s.Name, s.Bytes)
		return cfg.fetch(s)
	})
	if err != nil {
		return modelPaths{}, fmt.Errorf("automatic staging to MODEL_CACHE=%s: %w", cfg.cacheRoot, err)
	}
	log.Print("bootstrap: automatic staging complete; verified receipts saved")
	return paths, nil
}

func workerModel(ctx context.Context, root string, m model) (modelPaths, error) {
	cfg := bootstrapConfig{
		cacheRoot:  root,
		hubRoot:    env("HF_HUB_CACHE", defaultHFHubCache),
		stateRoot:  env("MODEL_BOOTSTRAP_STATE", filepath.Join(root, ".bootstrap")),
		sourceRoot: os.Getenv("MODEL_SOURCE_CACHE"),
	}
	switch env("MODEL_AUTO_STAGE", "0") {
	case "0":
	case "1":
		cfg.fetch = stageSource(ctx, m, "")
	default:
		return modelPaths{}, errors.New("MODEL_AUTO_STAGE must be 0 or 1")
	}
	return resolveModel(ctx, m, cfg)
}
