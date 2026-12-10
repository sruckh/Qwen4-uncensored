package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"regexp"
	"strings"
)

const maxChatTools = 128
const maxToolSpecBytes = 256 << 10

var toolNamePattern = regexp.MustCompile(`^[A-Za-z0-9_-]{1,64}$`)

type chatTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description,omitempty"`
		Parameters  json.RawMessage `json:"parameters,omitempty"`
		Strict      *bool           `json:"strict,omitempty"`
	} `json:"function"`
}

type chatToolChoice struct {
	Type     string `json:"type"`
	Function struct {
		Name string `json:"name"`
	} `json:"function"`
}

type chatToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string  `json:"name"`
		Arguments *string `json:"arguments"`
	} `json:"function"`
}

// Function descriptions and schemas inform generation only. The server never
// registers or executes a client's tools and never forwards other tool types.
func normalizeChatTools(fields map[string]json.RawMessage) error {
	names := make(map[string]bool)
	if raw, ok := fields["tools"]; ok {
		var tools []chatTool
		if len(raw) > maxToolSpecBytes || json.Unmarshal(raw, &tools) != nil || len(tools) > maxChatTools {
			return fmt.Errorf("tools must be an array of at most %d functions and %d bytes", maxChatTools, maxToolSpecBytes)
		}
		for i := range tools {
			tool := &tools[i]
			name := tool.Function.Name
			if tool.Type != "function" || !toolNamePattern.MatchString(name) || names[name] {
				return fmt.Errorf("tools[%d] must declare a function with a unique name (1–64 letters, digits, underscores or hyphens)", i)
			}
			names[name] = true
			if len(tool.Function.Parameters) == 0 || string(tool.Function.Parameters) == "null" {
				tool.Function.Parameters = nil
				continue
			}
			var schema map[string]any
			decoder := json.NewDecoder(bytes.NewReader(tool.Function.Parameters))
			decoder.UseNumber()
			if err := decoder.Decode(&schema); err != nil || schema == nil {
				return fmt.Errorf("tools[%d].function.parameters must be a JSON Schema object", i)
			}
			if err := validateToolSchema(schema, 0); err != nil {
				return fmt.Errorf("tools[%d].function.parameters: %w", i, err)
			}
			encoded, err := json.Marshal(schema)
			if err != nil {
				return err
			}
			tool.Function.Parameters = encoded
		}
		if len(tools) == 0 {
			delete(fields, "tools")
		} else {
			encoded, err := json.Marshal(tools)
			if err != nil {
				return err
			}
			fields["tools"] = encoded
		}
	}
	if err := normalizeToolChoice(fields, names); err != nil {
		return err
	}
	if raw, ok := fields["parallel_tool_calls"]; ok {
		var enabled bool
		if err := json.Unmarshal(raw, &enabled); err != nil {
			return errors.New("parallel_tool_calls must be a boolean")
		}
		if len(names) == 0 {
			delete(fields, "parallel_tool_calls")
		}
	}
	// The pinned engine rejects simultaneous JSON mode and active tools.
	if _, hasFormat := fields["response_format"]; hasFormat && len(names) > 0 {
		if string(fields["tool_choice"]) != `"none"` {
			return errors.New("response_format json_object cannot be combined with active tools")
		}
		// Some templates reject JSON mode if declarations are present at all.
		delete(fields, "tools")
		delete(fields, "tool_choice")
		delete(fields, "parallel_tool_calls")
	}
	return nil
}

func normalizeToolChoice(fields map[string]json.RawMessage, names map[string]bool) error {
	raw, ok := fields["tool_choice"]
	if !ok {
		return nil
	}
	var mode string
	if json.Unmarshal(raw, &mode) == nil {
		if !oneOf(mode, "auto", "none", "required") {
			return errors.New("tool_choice must be auto, none, required, or a named function")
		}
		if len(names) == 0 {
			if mode == "required" {
				return errors.New("tool_choice required needs at least one function in tools")
			}
			delete(fields, "tool_choice")
		} else {
			fields["tool_choice"] = json.RawMessage(fmt.Sprintf("%q", mode))
		}
		return nil
	}
	var choice chatToolChoice
	if json.Unmarshal(raw, &choice) != nil || choice.Type != "function" || !names[choice.Function.Name] {
		return errors.New("tool_choice must name a function declared in tools")
	}
	encoded, err := json.Marshal(choice)
	if err != nil {
		return err
	}
	fields["tool_choice"] = encoded
	return nil
}

// Allow local schema references but never let the engine resolve a schema
// against another file, URL, or service.
func validateToolSchema(node any, depth int) error {
	if depth > 64 {
		return errors.New("schema exceeds 64 levels of nesting")
	}
	switch n := node.(type) {
	case map[string]any:
		for key, value := range n {
			if oneOf(key, "$ref", "$dynamicRef", "$recursiveRef") {
				if ref, ok := value.(string); ok && !strings.HasPrefix(ref, "#") {
					return errors.New("only local JSON Schema references are allowed")
				}
			}
			if err := validateToolSchema(value, depth+1); err != nil {
				return err
			}
		}
	case []any:
		for _, value := range n {
			if err := validateToolSchema(value, depth+1); err != nil {
				return err
			}
		}
	}
	return nil
}

func validToolID(id string) bool { return len(id) <= 256 && strings.TrimSpace(id) != "" }

func validateMessageTools(message chatMessage) error {
	if message.Role == "tool" {
		if !validToolID(message.ToolCallID) || len(message.ToolCalls) != 0 {
			return errors.New("tool messages require a tool_call_id and must not declare tool_calls")
		}
	} else if message.ToolCallID != "" {
		return errors.New("tool_call_id belongs only on tool messages")
	}
	if len(message.ToolCalls) == 0 {
		return nil
	}
	if message.Role != "assistant" || len(message.ToolCalls) > maxChatTools {
		return errors.New("tool_calls is allowed only on assistant messages and is limited to 128 calls")
	}
	seen := make(map[string]bool)
	for _, call := range message.ToolCalls {
		if call.Type != "function" || !validToolID(call.ID) || seen[call.ID] ||
			!toolNamePattern.MatchString(call.Function.Name) || call.Function.Arguments == nil {
			return errors.New("assistant tool_calls require unique IDs, function names, and string arguments")
		}
		seen[call.ID] = true
	}
	return nil
}
