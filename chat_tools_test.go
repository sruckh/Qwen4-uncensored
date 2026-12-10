package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
)

const testTool = `{"type":"function","function":{"name":"record_observation","description":"Record image color","parameters":{"type":"object","properties":{"color":{"type":"string"}}}}}`
const testToolCall = `{"type":"function","id":"call_vision","function":{"name":"record_observation","arguments":"{\"color\":\"red\"}"}}`

func TestVisionAndClientToolsPassThroughGateway(t *testing.T) {
	img := testImage(t, "png", 64, 64)
	user := fmt.Sprintf(`{"role":"user","content":[{"type":"text","text":"What color is this?"},{"type":"image_url","image_url":{"url":%q}}]}`, img)
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var req struct {
			Messages   []chatMessage   `json:"messages"`
			Tools      []chatTool      `json:"tools"`
			Choice     chatToolChoice  `json:"tool_choice"`
			Parallel   *bool           `json:"parallel_tool_calls"`
			Stream     bool            `json:"stream"`
			AgentTools json.RawMessage `json:"agent_tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Messages) == 0 || len(req.Tools) != 1 {
			t.Errorf("unexpected proxy payload: %v", err)
			w.WriteHeader(400)
			return
		}
		if !strings.Contains(string(req.Messages[0].Content), img) || req.Tools[0].Function.Name != "record_observation" ||
			req.Choice.Function.Name != "record_observation" || req.Parallel == nil || *req.Parallel || len(req.AgentTools) != 0 {
			t.Error("gateway dropped image or tool fields, or forwarded an engine-only extension")
		}
		if len(req.Messages) == 1 && req.Stream {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: {\"choices\":[{\"delta\":{\"tool_calls\":[%s]},\"finish_reason\":\"tool_calls\"}]}\n\ndata: [DONE]\n\n", testToolCall)
			return
		}
		if len(req.Messages) != 3 || req.Messages[1].Role != "assistant" || len(req.Messages[1].Content) != 0 ||
			len(req.Messages[1].ToolCalls) != 1 || req.Messages[1].ToolCalls[0].ID != "call_vision" ||
			req.Messages[2].Role != "tool" || req.Messages[2].ToolCallID != "call_vision" || string(req.Messages[2].Content) != `"Recorded"` {
			t.Error("gateway did not preserve the tool-call round trip")
		}
		w.Header().Set("Content-Type", "application/json")
		io.WriteString(w, `{"choices":[{"message":{"content":"red"}}]}`)
	}))
	defer engine.Close()
	u, _ := url.Parse(engine.URL)
	var status atomic.Int32
	status.Store(ready)
	handler := gateway(&status, u, "test", "", 1, 4096)
	call := func(history string, stream bool) *httptest.ResponseRecorder {
		payload := fmt.Sprintf(`{"model":"test","messages":[%s],"tools":[%s],"tool_choice":{"type":"function","function":{"name":"record_observation"}},"parallel_tool_calls":false,"stream":%t,"agent_tools":"all"}`, history, testTool, stream)
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload))
		req.Header.Set("Content-Type", "application/json")
		w := httptest.NewRecorder()
		handler.ServeHTTP(w, req)
		return w
	}
	first := call(user, true)
	if first.Code != 200 || !strings.Contains(first.Body.String(), `"tool_calls"`) || !strings.Contains(first.Body.String(), "[DONE]") {
		t.Fatalf("streamed tool call did not pass through: %d %s", first.Code, first.Body)
	}
	follow := call(user+`,{"role":"assistant","content":null,"tool_calls":[`+testToolCall+`]},{"role":"tool","tool_call_id":"call_vision","content":"Recorded"}`, false)
	if follow.Code != 200 || !strings.Contains(follow.Body.String(), `"content":"red"`) || calls.Load() != 2 {
		t.Fatalf("follow-up failed: %d %s; calls=%d", follow.Code, follow.Body, calls.Load())
	}
}

func TestRejectUnsupportedToolOptionsAndExternalSchemaReferences(t *testing.T) {
	for _, tc := range []struct{ body, want string }{
		{`{"tools":[{"type":"web_search"}]}`, "must declare a function"},
		{`{"tools":[` + testTool + `,` + testTool + `]}`, "unique name"},
		{`{"tools":[{"type":"function","function":{"name":"record","parameters":{"$ref":"https://example.invalid/schema.json"}}}]}`, "only local JSON Schema references"},
		{`{"tool_choice":"required"}`, "needs at least one function"},
		{`{"tools":[` + testTool + `],"tool_choice":{"type":"function","function":{"name":"wrong"}}}`, "name a function declared in tools"},
		{`{"tools":[` + testTool + `],"response_format":{"type":"json_object"}}`, "cannot be combined with active tools"},
	} {
		var fields map[string]json.RawMessage
		if err := json.Unmarshal([]byte(tc.body), &fields); err != nil {
			t.Fatal(err)
		}
		if err := normalizeChatFields(fields); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("want %q, got %v", tc.want, err)
		}
	}
	var fields map[string]json.RawMessage
	if err := json.Unmarshal([]byte(`{"tools":[{"type":"function","function":{"name":"record","parameters":{"type":"object","properties":{"item":{"$ref":"#/$defs/item"}},"$defs":{"item":{"type":"string"}}}}}],"tool_choice":"auto"}`), &fields); err != nil {
		t.Fatal(err)
	}
	if err := normalizeChatFields(fields); err != nil || len(fields["tools"]) == 0 {
		t.Fatalf("valid local tool schema rejected: %v", err)
	}
}

func TestRejectInvalidToolHistory(t *testing.T) {
	for _, bad := range []string{
		`[{"role":"tool","content":"no ID"}]`,
		`[{"role":"user","content":"hello","tool_calls":[` + testToolCall + `]}]`,
		`[{"role":"assistant","tool_calls":[` + testToolCall + `,` + testToolCall + `]}]`,
		`[{"role":"assistant","tool_calls":[{"type":"function","id":"call_0","function":{"name":"record"}}]}]`,
	} {
		if _, _, err := validateMessages(json.RawMessage(bad)); err == nil {
			t.Errorf("unexpectedly accepted invalid tool history: %s", bad)
		}
	}
}
