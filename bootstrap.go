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

func resolveModel(ctx context.Context, m model, cfg bootstrapConfig) (string, error) {
	path, managedErr := managedBundle(ctx, cfg.hubRoot, cfg.stateRoot, m)
	if managedErr == nil {
		return path, nil
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	log.Printf("bootstrap: Runpod managed cache unavailable: %v", managedErr)

	path, err := cachedModel(cfg.cacheRoot, m)
	if err == nil {
		log.Print("bootstrap: using verified MODEL_CACHE")
		return path, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", fmt.Errorf("MODEL_CACHE is invalid; use a new cache directory or repair the existing cache: %w", err)
	}
	if cfg.sourceRoot != "" {
		log.Print("bootstrap: staging from verified MODEL_SOURCE_CACHE")
		path, sourceErr := stageFromCache(ctx, cfg.cacheRoot, cfg.sourceRoot, m)
		if sourceErr == nil || !errors.Is(sourceErr, os.ErrNotExist) {
			return path, sourceErr
		}
		log.Printf("bootstrap: MODEL_SOURCE_CACHE is incomplete: %v", sourceErr)
		err = sourceErr
	}
	if cfg.fetch == nil {
		return "", fmt.Errorf("no verified model (managed: %v; local: %w); check Runpod's Model field and HF_HUB_CACHE, pre-stage MODEL_CACHE, or set MODEL_AUTO_STAGE=1 with writable persistent storage", managedErr, err)
	}

	log.Print("bootstrap: automatic staging enabled; downloading only missing pinned files")
	path, err = stageModel(ctx, cfg.cacheRoot, m, func(s shard) (io.ReadCloser, error) {
		log.Printf("bootstrap: downloading %s (%d bytes)", s.Name, s.Bytes)
		return cfg.fetch(s)
	})
	if err != nil {
		return "", fmt.Errorf("automatic staging to MODEL_CACHE=%s: %w", cfg.cacheRoot, err)
	}
	log.Print("bootstrap: automatic staging complete; verified receipt saved")
	return path, nil
}

func workerModel(ctx context.Context, root string, m model) (string, error) {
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
		return "", errors.New("MODEL_AUTO_STAGE must be 0 or 1")
	}
	return resolveModel(ctx, m, cfg)
}

func stageFromCache(ctx context.Context, root, source string, m model) (string, error) {
	first, err := cachedModel(source, m)
	if err != nil {
		return "", fmt.Errorf("source model cache: %w", err)
	}
	return stageModel(ctx, root, m, func(s shard) (io.ReadCloser, error) {
		return os.Open(filepath.Join(filepath.Dir(first), s.Name))
	})
}
