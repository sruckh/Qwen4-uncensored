package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"strings"
)

const (
	// Runpod's load balancer drops requests over 30 MB, and base64 adds a third
	// to every image, so one 20 MiB image nearly fills a request.
	maxVisionBody = 30_000_000
	maxImages     = 8
	maxImageBytes = 20 << 20
	// Basalt decodes at most 64 megapixels per image and scales what it reads to
	// 16,384 tokens. The combined limit bounds host RAM while decoding.
	maxImagePixels   = 64 << 20
	maxRequestPixels = 128 << 20
	maxImageSide     = 16384
)

var errImageLimit = errors.New("image exceeds a worker limit")

func imageLimit(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{errImageLimit}, args...)...)
}

type chatMessage struct {
	Role       string          `json:"role"`
	Content    json.RawMessage `json:"content,omitempty"`
	Name       string          `json:"name,omitempty"`
	ToolCalls  []chatToolCall  `json:"tool_calls,omitempty"`
	ToolCallID string          `json:"tool_call_id,omitempty"`
}

type contentPart struct {
	Type     string       `json:"type"`
	Text     *string      `json:"text,omitempty"`
	ImageURL *inlineImage `json:"image_url,omitempty"`
}

type inlineImage struct {
	URL string `json:"url"`
}

// Normalize the message objects before forwarding. In particular, Basalt
// also accepts URLs and file paths; this gateway forwards inline image bytes only.
func validateMessages(raw json.RawMessage) ([]chatMessage, int, error) {
	var messages []chatMessage
	if json.Unmarshal(raw, &messages) != nil || len(messages) == 0 {
		return nil, 0, errors.New("messages must be a nonempty array")
	}
	images, pixels := 0, 0
	for i, message := range messages {
		if !oneOf(message.Role, "system", "user", "assistant", "tool") {
			return nil, 0, errors.New("message roles must be system, user, assistant, or tool")
		}
		if err := validateMessageTools(message); err != nil {
			return nil, 0, err
		}
		if len(message.Content) == 0 || string(message.Content) == "null" {
			if message.Role == "assistant" && len(message.ToolCalls) > 0 {
				messages[i].Content = nil
				continue
			}
			return nil, 0, errors.New("message content is required unless the assistant is returning tool_calls")
		}
		if message.Content[0] == '"' {
			continue
		}
		var parts []contentPart
		if json.Unmarshal(message.Content, &parts) != nil || len(parts) == 0 {
			return nil, 0, errors.New("message content must be a string or a nonempty array of text/image_url parts")
		}
		for _, part := range parts {
			switch part.Type {
			case "text":
				if part.Text == nil || part.ImageURL != nil {
					return nil, 0, errors.New("text parts must have string text")
				}
			case "image_url":
				if message.Role != "user" || part.ImageURL == nil || part.Text != nil {
					return nil, 0, errors.New("image_url parts require image_url.url and a user message")
				}
				images++
				if images > maxImages {
					return nil, 0, imageLimit("a request can hold at most %d images, counting those in earlier messages", maxImages)
				}
				n, err := inlineImagePixels(part.ImageURL.URL)
				if err != nil {
					return nil, 0, err
				}
				pixels += n
				if pixels > maxRequestPixels {
					return nil, 0, imageLimit("the images total more than %d megapixels", maxRequestPixels>>20)
				}
			default:
				return nil, 0, errors.New("only text and image_url content parts are supported")
			}
		}
		content, err := json.Marshal(parts)
		if err != nil {
			return nil, 0, err
		}
		messages[i].Content = content
	}
	return messages, images, nil
}

func inlineImagePixels(uri string) (int, error) {
	prefix, payload, ok := strings.Cut(uri, ",")
	format := ""
	if ok {
		switch prefix {
		case "data:image/png;base64":
			format = "png"
		case "data:image/jpeg;base64":
			format = "jpeg"
		}
	}
	if format == "" || payload == "" || strings.ContainsAny(payload, "\r\n") {
		return 0, errors.New("use an inline base64 PNG or JPEG data URI; remote URLs and file paths are not accepted")
	}
	if len(payload) > base64.StdEncoding.EncodedLen(maxImageBytes) {
		return 0, imageLimit("the file is larger than %d MiB", maxImageBytes>>20)
	}
	blob, err := base64.StdEncoding.Strict().DecodeString(payload)
	if err != nil {
		return 0, errors.New("invalid image base64")
	}
	if len(blob) > maxImageBytes {
		return 0, imageLimit("the file is %d bytes; the limit is %d MiB", len(blob), maxImageBytes>>20)
	}
	cfg, actual, err := image.DecodeConfig(bytes.NewReader(blob))
	if err != nil || actual != format {
		return 0, errors.New("invalid image header or mismatched image media type")
	}
	if cfg.Width < 1 || cfg.Height < 1 {
		return 0, errors.New("invalid image dimensions")
	}
	if cfg.Width > maxImageSide || cfg.Height > maxImageSide || cfg.Width*cfg.Height > maxImagePixels {
		return 0, imageLimit("the image is %dx%d; the limit is %d pixels per side and %d megapixels", cfg.Width, cfg.Height, maxImageSide, maxImagePixels>>20)
	}
	return cfg.Width * cfg.Height, nil
}
