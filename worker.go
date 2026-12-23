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
	"sync/atomic"
	"syscall"
	"time"
)

// A 252,144-token prompt is roughly 1 MB of English and several times that in
// escaped or non-Latin text.
const maxBody = 8 << 20

// Reply limit for requests that do not set one.
const defaultMaxTokens = 8192

const (
	starting int32 = iota
	ready
	failed
)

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
	gpuCtx, stopProbe := context.WithTimeout(ctx, 10*time.Second)
	card, err := probeGPU(gpuCtx)
	stopProbe()
	if err != nil {
		return err
	}
	p, err := loadProfile(card)
	if err != nil {
		return err
	}
	upstream := &url.URL{Scheme: "http", Host: net.JoinHostPort("127.0.0.1", strconv.Itoa(enginePort))}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var status atomic.Int32
	public := gateway(&status, upstream, m.Alias, os.Getenv("WORKER_AUTH_TOKEN"), p.Slots*2, p.Context)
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
		s := &http.Server{Handler: handler, ReadHeaderTimeout: 5 * time.Second, ReadTimeout: 60 * time.Second, IdleTimeout: 60 * time.Second, MaxHeaderBytes: 32 << 10}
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
	pack, err := workerModel(startup, root, m)
	if err != nil {
		return fmt.Errorf("model bootstrap failed: %w", err)
	}
	args := p.args(m, pack, enginePort)
	log.Printf("launching %s %q", engine, args)
	cmd := exec.CommandContext(ctx, engine, args...)
	cmd.Env = []string{"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG=C.UTF-8",
		"HOME=" + env("BASALT_HOME", "/tmp"), "PYTHONUNBUFFERED=1", "PYTHONDONTWRITEBYTECODE=1"}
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
			return fmt.Errorf("basalt stopped: %v", err)
		case <-deadline:
			status.Store(failed)
			_ = cmd.Process.Kill()
			<-done
			return fmt.Errorf("basalt startup: %w", startup.Err())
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

func gateway(status *atomic.Int32, target *url.URL, alias, secret string, active, maxContext int) http.Handler {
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
			data, code, err := chatBody(w, r, alias, maxContext)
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

func chatBody(w http.ResponseWriter, r *http.Request, alias string, maxContext int) ([]byte, int, error) {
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
	max := defaultMaxTokens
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
	// The engine stops at the context limit anyway, so cap the budget
	// instead of rejecting an otherwise valid request.
	if max > maxContext-1 {
		max = maxContext - 1
	}
	fields["max_tokens"] = json.RawMessage(strconv.Itoa(max))
	data, err = json.Marshal(fields)
	return data, 400, err
}

// OpenAI clients may attach metadata and provider-specific options to a
// completion. Only pass known inference fields to Basalt, whose API also
// accepts engine extensions we do not expose. Never silently drop media inputs.
func normalizeChatFields(fields map[string]json.RawMessage) error {
	for key, value := range fields {
		if !oneOf(key, "model", "messages") && string(value) == "null" {
			delete(fields, key)
			continue
		}
		switch key {
		case "model", "messages", "stream", "max_tokens", "max_completion_tokens", "temperature",
			"top_p", "top_k", "min_p", "seed", "stop", "frequency_penalty", "presence_penalty", "n",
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
		source = f.String("source", "", "directory with the local .basalt pack; unset downloads the pinned file")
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
		path, err := stageModel(ctx, *cache, m, stageSource(ctx, m, *source))
		if err == nil {
			log.Printf("verified model staged: %s", path)
		}
		return err
	case "verify-model":
		return verifyModel(ctx, *cache, m)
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
