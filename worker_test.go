package main

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func fixtureModel() (model, map[string]string) {
	blobs := map[string]string{"first.gguf": "GGUF:part1", "second.gguf": "GGUF:part2"}
	m := model{Revision: "test-revision"}
	for _, name := range []string{"first.gguf", "second.gguf"} {
		data := blobs[name]
		m.Shards = append(m.Shards, shard{Name: name, Bytes: int64(len(data)), SHA256: fmt.Sprintf("%x", sha256.Sum256([]byte(data)))})
	}
	return m, blobs
}

func TestLockedModel(t *testing.T) {
	m := lockedModel()
	if m.Repo != "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF" || m.Revision != "95e7771c7eddf10c46201b6f425bf03d353b175c" || m.Alias != "Qwen4-35B-A3B-Uncensored-AD-Q5_K_M" || len(m.Shards) != 2 {
		t.Fatal("model lock does not match required model")
	}
	wantProjector := shard{Name: "mmproj-Qwen4-35B-A3B-F16.gguf", Bytes: 899283104, SHA256: "2cbab98319622627295d8bc182e79e504e5417c868633119fe1c0037561f1855"}
	if m.Projector != wantProjector {
		t.Fatalf("unexpected projector: %+v", m.Projector)
	}
	for i, s := range m.Shards {
		if s.Name != fmt.Sprintf("%s-%05d-of-00002.gguf", m.Alias, i+1) || len(s.SHA256) != 64 || s.Bytes != []int64{28292243744, 15360344256}[i] {
			t.Fatalf("unexpected shard: %+v", s)
		}
	}
}

func TestStagingRejectsCorruptionAndReusesVerifiedRevision(t *testing.T) {
	root := t.TempDir()
	m, blobs := fixtureModel()
	if _, err := cachedModel(root, m); !os.IsNotExist(err) {
		t.Fatalf("expected missing cache, got %v", err)
	}
	open := func(s shard) (io.ReadCloser, error) { return io.NopCloser(strings.NewReader(blobs[s.Name])), nil }
	bad := func(s shard) (io.ReadCloser, error) {
		if s == m.Shards[1] {
			return io.NopCloser(strings.NewReader("GGUF:wrong")), nil
		}
		return open(s)
	}
	ctx := context.Background()
	if _, err := stageModel(ctx, root, m, bad); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("expected digest failure, got %v", err)
	}
	if _, err := os.Stat(filepath.Join(root, m.Revision)); !os.IsNotExist(err) {
		t.Fatalf("corrupt cache promoted: %v", err)
	}
	p, err := stageModel(ctx, root, m, open)
	if err != nil || filepath.Base(p) != "first.gguf" {
		t.Fatalf("stage=%s, err=%v", p, err)
	}
	_, err = stageModel(ctx, root, m, func(shard) (io.ReadCloser, error) { t.Fatal("opened source on warm cache"); return nil, nil })
	if err != nil {
		t.Fatal(err)
	}
	if err = verifyModel(ctx, root, m); err != nil {
		t.Fatal(err)
	}
	if err = os.Remove(filepath.Join(filepath.Dir(p), "second.gguf")); err != nil {
		t.Fatal(err)
	}
	if _, err = cachedModel(root, m); !os.IsNotExist(err) {
		t.Fatalf("cache accepted missing shard: %v", err)
	}
	if _, err = stageModel(ctx, root, m, open); !os.IsNotExist(err) {
		t.Fatalf("existing revision was overwritten: %v", err)
	}
}

func TestRehashDetectsSameSizeCorruption(t *testing.T) {
	root := t.TempDir()
	m, blobs := fixtureModel()
	ctx := context.Background()
	p, err := stageModel(ctx, root, m, func(s shard) (io.ReadCloser, error) { return io.NopCloser(strings.NewReader(blobs[s.Name])), nil })
	if err != nil {
		t.Fatal(err)
	}
	stat, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.Chmod(p, 0644); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(p, []byte("GGUF:wrong"), 0644); err != nil {
		t.Fatal(err)
	}
	if err = os.Chtimes(p, stat.ModTime(), stat.ModTime().Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	if _, err = cachedModel(root, m); err == nil {
		t.Fatal("cache accepted changed mtime")
	}
	if err = os.Chtimes(p, stat.ModTime(), stat.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err = verifyModel(ctx, root, m); err == nil || !strings.Contains(err.Error(), "SHA-256") {
		t.Fatalf("expected strict digest failure, got %v", err)
	}
}

func TestReadinessMethodsAndTextValidation(t *testing.T) {
	var status atomic.Int32
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		data, _ := io.ReadAll(r.Body)
		if r.Header.Get("Authorization") != "" || r.Header.Get("X-Worker-Token") != "" || r.URL.RawQuery != "" || !strings.Contains(string(data), `"max_tokens":2`) {
			t.Error("unexpected forwarded request")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"choices":[{"message":{"content":"text"}}]}`)
	}))
	defer engine.Close()
	u, _ := url.Parse(engine.URL)
	g := gateway(&status, u, "test", "secret", 2, 2048)
	call := func(path, method, auth, request string) int {
		r := httptest.NewRequest(method, path, strings.NewReader(request))
		r.Header.Set("Content-Type", "application/json")
		r.Header.Set("Authorization", "Bearer platform-only")
		r.Header.Set("X-Worker-Token", auth)
		w := httptest.NewRecorder()
		g.ServeHTTP(w, r)
		return w.Code
	}
	chat := `{"model":"test","messages":[{"role":"user","content":"hi"}],"max_completion_tokens":2}`
	if got := call("/ping", "GET", "", ""); got != 204 {
		t.Errorf("initializing ping=%d", got)
	}
	if got := call("/v1/chat/completions", "POST", "secret", chat); got != 503 {
		t.Errorf("inactive chat=%d", got)
	}
	status.Store(ready)
	if got := call("/ping", "GET", "", ""); got != 200 {
		t.Errorf("ready ping=%d", got)
	}
	for _, x := range []struct {
		path, method, auth, body string
		want                     int
	}{
		{"/v1/chat/completions?test=1", "POST", "secret", chat, 200},
		{"/v1/chat/completions", "POST", "", chat, 401},
		{"/v1/chat/completions", "GET", "secret", chat, 405},
		{"/v1/chat/completions", "POST", "secret", strings.Repeat("x", maxBody+1), 413},
		{"/v1/chat/completions", "POST", "secret", strings.Replace(chat, `"hi"`, `[{"type":"image_url"}]`, 1), 400},
		{"/v1/chat/completions", "POST", "secret", strings.Replace(chat, "test", "wrong", 1), 400},
		{"/v1/chat/completions", "POST", "secret", strings.Replace(chat, `tokens":2`, `tokens":4096`, 1), 200},
		{"/v1/chat/completions", "POST", "secret", strings.Replace(chat, `tokens":2`, `tokens":0`, 1), 400},
		{"/props", "GET", "secret", "", 404},
		{"/tools", "POST", "secret", chat, 404},
	} {
		if got := call(x.path, x.method, x.auth, x.body); got != x.want {
			t.Errorf("%s %s: got %d want %d", x.method, x.path, got, x.want)
		}
	}
	status.Store(failed)
	if got := call("/ping", "GET", "", ""); got != 503 || calls.Load() != 2 {
		t.Fatalf("failed ping=%d upstream calls=%d", got, calls.Load())
	}
}

func TestStreamingAndBoundedAdmission(t *testing.T) {
	release := make(chan struct{})
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = io.WriteString(w, "data: hello\n\n")
		w.(http.Flusher).Flush()
		<-release
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
	}))
	defer engine.Close()
	u, _ := url.Parse(engine.URL)
	var status atomic.Int32
	status.Store(ready)
	server := httptest.NewServer(gateway(&status, u, "test", "", 1, 2048))
	defer server.Close()
	defer close(release)
	client := &http.Client{Timeout: 2 * time.Second}
	request := `{"model":"test","messages":[{"role":"user","content":"hi"}],"stream":true}`
	post := func() *http.Response {
		r, err := client.Post(server.URL+"/v1/chat/completions", "application/json", strings.NewReader(request))
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	r := post()
	defer r.Body.Close()
	buf := make([]byte, len("data: hello\n\n"))
	if _, err := io.ReadFull(r.Body, buf); err != nil || string(buf) != "data: hello\n\n" {
		t.Fatalf("SSE chunk buffered: %s %v", buf, err)
	}
	overflow := post()
	defer overflow.Body.Close()
	if overflow.StatusCode != 429 {
		t.Errorf("second request should be rejected at capacity: %d", overflow.StatusCode)
	}
}

func TestProfileUsesFixedPerSlotContextAndNoFit(t *testing.T) {
	t.Setenv("SLOTS", "4")
	t.Setenv("CONTEXT_PER_SLOT", "4096")
	t.Setenv("IMAGE_MIN_TOKENS", "1024")
	t.Setenv("IMAGE_MAX_TOKENS", "1024")
	t.Setenv("UBATCH", "2048")
	t.Setenv("BATCH", "2048")
	t.Setenv("MMPROJ_OFFLOAD", "on")
	p, err := loadProfile()
	if err != nil {
		t.Fatal(err)
	}
	args := strings.Join(p.args(lockedModel(), modelPaths{Weights: "shard1", Projector: "projector.gguf"}, 8081), " ")
	for _, a := range []string{"--ctx-size 16384", "--parallel 4", "--fit off", "--no-kv-unified", "--cont-batching", "--no-agent", "--jinja", "--cpu-moe", "--mmproj projector.gguf", "--image-min-tokens 1024", "--image-max-tokens 1024", "--mmproj-offload"} {
		if !strings.Contains(args, a) {
			t.Errorf("missing %s", a)
		}
	}
	t.Setenv("CACHE_V", "q8_0")
	t.Setenv("FLASH_ATTN", "off")
	if _, err = loadProfile(); err == nil {
		t.Fatal("quantized V without Flash Attention accepted")
	}
}
