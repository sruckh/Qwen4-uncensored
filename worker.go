package main

import (
	"bytes"
	"context"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"mime"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
)

const engine = "/app/llama-server"
const engineRevision = "1579b02545274244eb159d204218d8dfab37baf0"
const maxBody = 1 << 20

const (
	starting int32 = iota
	ready
	failed
)

type profile struct {
	Name, CPUMoE, Lazy, Flash, CacheK, CacheV, ProjectorOffload string
	Slots, ContextPerSlot, Batch, UBatch, ExpertCache, Threads  int
	ImageMinTokens, ImageMaxTokens                              int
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

func loadProfile() (profile, error) {
	p := profile{
		Name: env("PROFILE", "baseline"), CPUMoE: env("CPU_MOE_LAYERS", "all"),
		Lazy: env("PLE_LAZY", "on"), Flash: env("FLASH_ATTN", "auto"),
		CacheK: env("CACHE_K", "f16"), CacheV: env("CACHE_V", "f16"),
		ProjectorOffload: env("MMPROJ_OFFLOAD", "on"),
	}
	var err error
	for _, x := range []struct {
		dst                 *int
		key                 string
		fallback, low, high int
	}{
		{&p.Slots, "SLOTS", 2, 1, 8}, {&p.ContextPerSlot, "CONTEXT_PER_SLOT", 8192, 2048, 32768},
		{&p.Batch, "BATCH", 2048, 64, 4096}, {&p.UBatch, "UBATCH", 2048, 64, 4096},
		{&p.ExpertCache, "EXPERT_CACHE_MIB", 0, 0, 16384}, {&p.Threads, "CPU_THREADS", 4, 1, 128},
		{&p.ImageMinTokens, "IMAGE_MIN_TOKENS", 1024, 128, 2048},
		{&p.ImageMaxTokens, "IMAGE_MAX_TOKENS", 1024, 128, 2048},
	} {
		if *x.dst, err = integer(x.key, x.fallback, x.low, x.high); err != nil {
			return p, err
		}
	}
	if p.CPUMoE != "all" {
		n, err := strconv.Atoi(p.CPUMoE)
		if err != nil || n < 0 || n > 40 || (n == 0 && p.ExpertCache != 0) {
			return p, errors.New("CPU_MOE_LAYERS must be all or 0..40; an expert cache requires CPU experts")
		}
	}
	if p.UBatch > p.Batch || !oneOf(p.Lazy, "on", "auto", "off") || !oneOf(p.Flash, "on", "auto", "off") ||
		!oneOf(p.CacheK, "f16", "q8_0") || !oneOf(p.CacheV, "f16", "q8_0") || (p.CacheV != "f16" && p.Flash != "on") {
		return p, errors.New("invalid batch or cache configuration; UBATCH <= BATCH and quantized V requires FLASH_ATTN=on")
	}
	if !oneOf(p.ProjectorOffload, "on", "off") {
		return p, errors.New("MMPROJ_OFFLOAD must be on or off")
	}
	if p.ImageMinTokens > p.ImageMaxTokens || p.ImageMaxTokens > p.UBatch/2 || p.ImageMaxTokens*maxImages >= p.ContextPerSlot {
		return p, fmt.Errorf("invalid image budget: need IMAGE_MIN_TOKENS <= IMAGE_MAX_TOKENS <= UBATCH/2 and CONTEXT_PER_SLOT > %d * IMAGE_MAX_TOKENS (got min=%d max=%d ubatch=%d context=%d)", maxImages, p.ImageMinTokens, p.ImageMaxTokens, p.UBatch, p.ContextPerSlot)
	}
	return p, nil
}

func (p profile) args(m model, paths modelPaths, port int) []string {
	a := []string{"-m", paths.Weights, "--mmproj", paths.Projector,
		"--image-min-tokens", strconv.Itoa(p.ImageMinTokens), "--image-max-tokens", strconv.Itoa(p.ImageMaxTokens),
		"--alias", m.Alias, "--host", "127.0.0.1", "--port", strconv.Itoa(port),
		"--no-webui", "--no-agent", "--jinja", "--cont-batching", "--no-kv-unified", "--fit", "off", "--gpu-layers", "all",
		"--load-mode", "mmap", "--lazy-mode", p.Lazy, "--override-tensor", `^per_layer_token_embd\.weight$=CPU`,
		"--ctx-size", strconv.Itoa(p.Slots * p.ContextPerSlot), "--parallel", strconv.Itoa(p.Slots),
		"--batch-size", strconv.Itoa(p.Batch), "--ubatch-size", strconv.Itoa(p.UBatch), "--flash-attn", p.Flash,
		"--cache-type-k", p.CacheK, "--cache-type-v", p.CacheV, "--threads", strconv.Itoa(p.Threads),
		"--threads-batch", strconv.Itoa(p.Threads), "--reasoning", "off"}
	if p.CPUMoE == "all" {
		a = append(a, "--cpu-moe")
	} else {
		a = append(a, "--n-cpu-moe", p.CPUMoE)
	}
	if p.ExpertCache != 0 {
		a = append(a, "--moe-cache-mib", strconv.Itoa(p.ExpertCache))
	}
	if p.ProjectorOffload == "off" {
		a = append(a, "--no-mmproj-offload")
	} else {
		a = append(a, "--mmproj-offload")
	}
	return a
}

func checkGPU(ctx context.Context) error {
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return fmt.Errorf("cannot query NVIDIA GPU (requires the container GPU runtime): %w", err)
	}
	line := strings.TrimSpace(string(out))
	log.Printf("GPU probe: %q engine_commit=%s", line, engineRevision)
	fields := strings.Split(line, ",")
	if strings.Contains(line, "\n") || len(fields) != 3 {
		return errors.New("expected one visible NVIDIA GPU with name, memory, and driver information")
	}
	mib, err := strconv.Atoi(strings.TrimSpace(fields[1]))
	if err != nil {
		return fmt.Errorf("NVIDIA GPU %q did not report memory.total in MiB: %w", strings.TrimSpace(fields[0]), err)
	}
	// Runpod labels capacity in GB; nvidia-smi reports whole MiB. Round the
	// decimal 24 GB floor up to the next whole MiB without imposing a maximum.
	const bytesPerMiB = 1 << 20
	const minVRAMMiB = (24_000_000_000 + bytesPerMiB - 1) / bytesPerMiB
	if mib < minVRAMMiB {
		return fmt.Errorf("NVIDIA GPU %q reports %d MiB VRAM; need at least 24 GB (%d MiB)", strings.TrimSpace(fields[0]), mib, minVRAMMiB)
	}
	return nil
}

func serve(ctx context.Context, root string, m model) error {
	port, err := integer("PORT", 8080, 1, 65535)
	if err != nil {
		return err
	}
	healthPort, err := integer("PORT_HEALTH", port, 1, 65535)
	if err != nil {
		return err
	}
	if env("HEALTH_CHECK_PATH", "/ping") != "/ping" {
		return errors.New("HEALTH_CHECK_PATH must be /ping")
	}
	enginePort, err := integer("ENGINE_PORT", 8081, 1024, 65535)
	if err != nil {
		return err
	}
	if port == enginePort || healthPort == enginePort {
		return errors.New("ENGINE_PORT must differ from public and health ports")
	}
	startup, err := integer("STARTUP_SECONDS", 900, 30, 7200)
	if err != nil {
		return err
	}
	p, err := loadProfile()
	if err != nil {
		return err
	}
	upstream := &url.URL{Scheme: "http", Host: net.JoinHostPort("127.0.0.1", strconv.Itoa(enginePort))}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var status atomic.Int32
	public := gateway(&status, upstream, m.Alias, os.Getenv("WORKER_AUTH_TOKEN"), p.Slots*2, p.ContextPerSlot)
	ports := []int{port}
	if port != healthPort {
		ports = append(ports, healthPort)
	}
	errs := make(chan error, len(ports))
	var servers []*http.Server
	defer func() {
		status.Store(failed)
		shutdown, stop := context.WithTimeout(context.Background(), 5*time.Second)
		defer stop()
		for _, s := range servers {
			if err := s.Shutdown(shutdown); err != nil {
				s.Close()
			}
		}
	}()
	for _, n := range ports {
		listener, err := net.Listen("tcp", net.JoinHostPort("0.0.0.0", strconv.Itoa(n)))
		if err != nil {
			return err
		}
		handler := public
		if n != port {
			handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/ping" || r.URL.RawPath != "" {
					http.NotFound(w, r)
					return
				}
				public.ServeHTTP(w, r)
			})
		}
		s := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 20 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 32 << 10}
		servers = append(servers, s)
		go func() { errs <- s.Serve(listener) }()
	}
	log.Printf("initializing profile=%+v model_revision=%s", p, m.Revision)
	child := make(chan error, 1)
	go func() { child <- supervise(ctx, &status, root, m, p, enginePort, time.Duration(startup)*time.Second) }()
	select {
	case err := <-child:
		return err
	case err := <-errs:
		cancel()
		<-child
		return err
	case <-ctx.Done():
		<-child
		return nil
	}
}

func supervise(ctx context.Context, status *atomic.Int32, root string, m model, p profile, enginePort int, timeout time.Duration) error {
	defer status.Store(failed)
	startup, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	gpuCtx, stop := context.WithTimeout(startup, 10*time.Second)
	err := checkGPU(gpuCtx)
	stop()
	if err != nil {
		return err
	}
	paths, err := workerModel(startup, root, m)
	if err != nil {
		return fmt.Errorf("model bootstrap failed: %w", err)
	}
	args := p.args(m, paths, enginePort)
	log.Printf("launching %s %q", engine, args)
	cmd := exec.CommandContext(ctx, engine, args...)
	cmd.Env = []string{"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG=C.UTF-8"}
	for _, name := range []string{"LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "NVIDIA_VISIBLE_DEVICES"} {
		if val, exists := os.LookupEnv(name); exists {
			cmd.Env = append(cmd.Env, name+"="+val)
		}
	}
	cmd.Cancel = func() error { return cmd.Process.Signal(syscall.SIGTERM) }
	cmd.WaitDelay = 10 * time.Second
	cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	client := &http.Client{Timeout: 500 * time.Millisecond, Transport: &http.Transport{}}
	defer client.CloseIdleConnections()
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	deadline := startup.Done()
	wasReady := false
	for {
		select {
		case <-ctx.Done():
			<-done
			return nil
		case err := <-done:
			return fmt.Errorf("llama-server stopped: %v", err)
		case <-deadline:
			status.Store(failed)
			_ = cmd.Process.Kill()
			<-done
			return fmt.Errorf("llama-server startup: %w", startup.Err())
		case <-ticker.C:
			req, _ := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", enginePort), nil)
			resp, err := client.Do(req)
			healthy := err == nil && resp.StatusCode == http.StatusOK
			if resp != nil {
				_, _ = io.CopyN(io.Discard, resp.Body, 4096)
				resp.Body.Close()
			}
			if healthy {
				if !wasReady {
					log.Print("model ready")
					deadline = nil
					cancel()
					wasReady = true
				}
				status.Store(ready)
			} else if wasReady {
				status.Store(failed)
			}
		}
	}
}

func gateway(status *atomic.Int32, target *url.URL, alias, secret string, active, contextPerSlot int) http.Handler {
	proxy := &httputil.ReverseProxy{
		Rewrite: func(r *httputil.ProxyRequest) {
			r.SetURL(target)
			r.Out.URL.RawQuery = ""
			r.Out.Header = make(http.Header)
			if r.In.Method == http.MethodPost {
				r.Out.Header.Set("Content-Type", "application/json")
			}
		},
		Transport: &http.Transport{DialContext: (&net.Dialer{Timeout: 2 * time.Second}).DialContext, MaxIdleConnsPerHost: active},
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, _ error) {
			apiError(w, 503, "inference engine unavailable")
		},
	}
	limit := make(chan struct{}, active)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-store")
		if r.URL.RawPath != "" {
			http.NotFound(w, r)
			return
		}
		switch r.URL.Path {
		case "/ping":
			if r.Method != http.MethodGet {
				w.Header().Set("Allow", "GET")
				apiError(w, 405, "method not allowed")
				return
			}
			switch status.Load() {
			case ready:
				w.WriteHeader(200)
			case starting:
				w.WriteHeader(204)
			default:
				w.WriteHeader(503)
			}
			return
		case "/v1/models", "/v1/chat/completions":
		default:
			http.NotFound(w, r)
			return
		}
		if secret != "" && subtle.ConstantTimeCompare([]byte(r.Header.Get("X-Worker-Token")), []byte(secret)) != 1 {
			apiError(w, 401, "worker authentication required")
			return
		}
		if status.Load() != ready {
			apiError(w, 503, "model not ready")
			return
		}
		want := http.MethodGet
		if r.URL.Path == "/v1/chat/completions" {
			want = http.MethodPost
		}
		if r.Method != want {
			w.Header().Set("Allow", want)
			apiError(w, 405, "method not allowed")
			return
		}
		if want == http.MethodPost {
			select {
			case limit <- struct{}{}:
				defer func() { <-limit }()
			default:
				w.Header().Set("Retry-After", "1")
				apiError(w, 429, "worker at capacity")
				return
			}
			data, code, err := chatBody(w, r, alias, contextPerSlot)
			if err != nil {
				apiError(w, code, err.Error())
				return
			}
			r.Body = io.NopCloser(bytes.NewReader(data))
			r.ContentLength = int64(len(data))
			r.TransferEncoding = nil
		}
		ctx, cancel := context.WithTimeout(r.Context(), 10*time.Minute)
		defer cancel()
		proxy.ServeHTTP(w, r.WithContext(ctx))
	})
}

func apiError(w http.ResponseWriter, code int, message string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(map[string]any{"error": map[string]any{"message": message, "code": code}})
}

func chatBody(w http.ResponseWriter, r *http.Request, alias string, contextPerSlot int) ([]byte, int, error) {
	if media, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); media != "application/json" {
		return nil, 415, errors.New("expected application/json")
	}
	body := http.MaxBytesReader(w, r.Body, maxVisionBody)
	defer body.Close()
	data, err := io.ReadAll(body)
	if _, oversized := errors.AsType[*http.MaxBytesError](err); oversized {
		return nil, 413, errors.New("request body too large")
	}
	if err != nil {
		return nil, 400, errors.New("cannot read request")
	}
	var fields map[string]json.RawMessage
	if json.Unmarshal(data, &fields) != nil || fields == nil {
		if len(data) > maxBody {
			return nil, 413, errors.New("request body too large")
		}
		return nil, 400, errors.New("expected a JSON object")
	}
	if err := normalizeChatFields(fields); err != nil {
		return nil, 400, err
	}
	var name string
	if json.Unmarshal(fields["model"], &name) != nil || name != alias {
		return nil, 400, errors.New("use the deployed model alias from /v1/models")
	}
	msgs, images, err := validateMessages(fields["messages"])
	if errors.Is(err, errImageLimit) {
		return nil, 413, err
	}
	if err != nil {
		return nil, 400, err
	}
	if images == 0 && len(data) > maxBody {
		return nil, 413, errors.New("text-only request body too large")
	}
	fields["messages"], err = json.Marshal(msgs)
	if err != nil {
		return nil, 400, err
	}
	max := 256
	if raw, ok := fields["max_completion_tokens"]; ok {
		if _, both := fields["max_tokens"]; both {
			return nil, 400, errors.New("provide only one output token limit")
		}
		fields["max_tokens"] = raw
		delete(fields, "max_completion_tokens")
	}
	if raw, ok := fields["max_tokens"]; ok {
		if max, err = strconv.Atoi(string(raw)); err != nil {
			return nil, 400, errors.New("output token limit must be an integer")
		}
	}
	if n, ok := fields["n"]; ok && string(n) != "1" {
		return nil, 400, errors.New("only n=1 is supported")
	}
	if max < 1 {
		return nil, 400, errors.New("output token limit must be a positive integer")
	}
	// Many OpenAI clients send a large default output budget (often 4096).
	// The engine stops at the slot's context limit anyway, so cap the budget
	// instead of rejecting an otherwise valid request.
	if max > contextPerSlot-1 {
		max = contextPerSlot - 1
	}
	fields["max_tokens"] = json.RawMessage(strconv.Itoa(max))
	data, err = json.Marshal(fields)
	return data, 400, err
}

// OpenAI clients may attach metadata and provider-specific options to a
// completion. Only pass known inference fields to llama.cpp, whose API also
// accepts engine extensions we do not expose. Never silently drop media inputs.
func normalizeChatFields(fields map[string]json.RawMessage) error {
	for key, value := range fields {
		if !oneOf(key, "model", "messages") && string(value) == "null" {
			delete(fields, key)
			continue
		}
		switch key {
		case "model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature",
			"top_p", "top_k", "min_p", "seed", "stop", "frequency_penalty", "presence_penalty", "n", "cache_prompt", "ignore_eos",
			"tools", "tool_choice", "parallel_tool_calls":
			// Tool-specific fields are validated together below.
		case "stream_options":
			var opts struct {
				IncludeUsage *bool `json:"include_usage"`
			}
			if err := json.Unmarshal(value, &opts); err != nil {
				return errors.New("stream_options must be an object with optional boolean include_usage")
			}
			if opts.IncludeUsage == nil {
				delete(fields, key)
			} else {
				fields[key] = json.RawMessage(`{"include_usage":` + strconv.FormatBool(*opts.IncludeUsage) + `}`)
			}
		case "modalities":
			var modes []string
			if err := json.Unmarshal(value, &modes); err != nil || (len(modes) != 0 && (len(modes) != 1 || modes[0] != "text")) {
				return errors.New("modalities supports only text output; images belong in messages[].content")
			}
			delete(fields, key)
		case "response_format":
			var output struct {
				Type       string          `json:"type"`
				Schema     json.RawMessage `json:"schema"`
				JSONSchema json.RawMessage `json:"json_schema"`
			}
			if err := json.Unmarshal(value, &output); err != nil || !oneOf(output.Type, "text", "json_object") ||
				(len(output.Schema) != 0 && string(output.Schema) != "null") || (len(output.JSONSchema) != 0 && string(output.JSONSchema) != "null") {
				return errors.New("response_format supports text or json_object without a custom schema")
			}
			if output.Type == "text" {
				delete(fields, key)
			} else {
				fields[key] = json.RawMessage(`{"type":"json_object"}`)
			}
		case "functions":
			var tools []json.RawMessage
			if err := json.Unmarshal(value, &tools); err != nil || len(tools) != 0 {
				return fmt.Errorf("%s: tool calling is not supported", key)
			}
			delete(fields, key)
		case "function_call":
			var mode string
			if err := json.Unmarshal(value, &mode); err != nil || !oneOf(mode, "auto", "none") {
				return fmt.Errorf("%s: tool calling is not supported", key)
			}
			delete(fields, key)
		case "input", "prompt", "image", "images", "image_url", "input_image", "audio", "input_audio", "video", "input_video":
			return fmt.Errorf("unsupported top-level field %q: use Chat Completions messages with text and inline image_url content parts", key)
		case "web_search_options", "prediction":
			return fmt.Errorf("unsupported chat request field %q", key)
		default:
			delete(fields, key)
		}
	}
	return normalizeChatTools(fields)
}

func run(ctx context.Context, args []string) error {
	m := lockedModel()
	mode := "serve"
	if len(args) > 0 {
		mode, args = args[0], args[1:]
	}
	f := flag.NewFlagSet(mode, flag.ContinueOnError)
	cache := f.String("cache", env("MODEL_CACHE", "/runpod-volume/models"), "verified model cache root")
	var source *string
	if mode == "stage-model" {
		source = f.String("source", "", "directory with the local shards and F16 projector; unset downloads missing pinned files")
	}
	if err := f.Parse(args); err != nil {
		return err
	}
	if f.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	switch mode {
	case "serve":
		return serve(ctx, *cache, m)
	case "stage-model":
		paths, err := stageBundle(ctx, *cache, m, stageSource(ctx, m, *source))
		if err == nil {
			log.Printf("verified model staged: %s; projector: %s", paths.Weights, paths.Projector)
		}
		return err
	case "verify-model":
		return verifyBundle(ctx, *cache, m)
	default:
		return errors.New("expected serve, stage-model, or verify-model")
	}
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, os.Args[1:]); err != nil {
		log.Print(err)
		os.Exit(1)
	}
}
