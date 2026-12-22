package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/jpeg"
	"image/png"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
	"testing"
)

func testImage(t *testing.T, format string, width, height int) string {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, width, height))
	var out bytes.Buffer
	var err error
	if format == "png" {
		err = png.Encode(&out, img)
	} else {
		err = jpeg.Encode(&out, img, nil)
	}
	if err != nil {
		t.Fatal(err)
	}
	return "data:image/" + format + ";base64," + base64.StdEncoding.EncodeToString(out.Bytes())
}

func TestVisionGatewayForwardsOnlyValidatedInlineImages(t *testing.T) {
	pngURI := testImage(t, "png", 64, 64)
	jpegURI := testImage(t, "jpeg", 32, 32)
	largePixels := testImage(t, "png", 1600, 1600)
	wide := testImage(t, "png", maxImageSide+1, 1)
	var calls atomic.Int32
	engine := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var payload struct{ Messages []chatMessage }
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || len(payload.Messages) != 1 {
			t.Errorf("decode forwarded request: %v", err)
			w.WriteHeader(400)
			return
		}
		var parts []contentPart
		if err := json.Unmarshal(payload.Messages[0].Content, &parts); err != nil || len(parts) != 3 ||
			parts[0].Text == nil || *parts[0].Text != "Compare" ||
			parts[1].ImageURL == nil || parts[1].ImageURL.URL != pngURI ||
			parts[2].ImageURL == nil || parts[2].ImageURL.URL != jpegURI {
			t.Errorf("validated image parts not forwarded: %v", err)
		}
		if strings.Contains(string(payload.Messages[0].Content), "detail") {
			t.Error("unvalidated image metadata forwarded")
		}
		w.WriteHeader(200)
	}))
	defer engine.Close()
	var status atomic.Int32
	status.Store(ready)
	upstream, _ := url.Parse(engine.URL)
	g := gateway(&status, upstream, "test", "", 1, 2048)
	part := func(uri string) string {
		return fmt.Sprintf(`{"type":"image_url","image_url":{"url":%q,"detail":"auto"}}`, uri)
	}
	cases := []struct {
		name, role, parts string
		code              int
	}{
		{"images", "user", `{"type":"text","text":"Compare"},` + part(pngURI) + "," + part(jpegURI), 200},
		{"remote", "user", part("https://example.invalid/image.png"), 400},
		{"file", "user", part("file:///example-image.png"), 400},
		{"invalid base64", "user", part("data:image/png;base64,%%%"), 400},
		{"wrong mime", "user", part(strings.Replace(jpegURI, "image/jpeg", "image/png", 1)), 400},
		{"wrong role", "system", part(pngURI), 400},
		{"too many", "user", strings.Join([]string{part(pngURI), part(pngURI), part(pngURI)}, ","), 413},
		{"combined pixels", "user", part(largePixels) + "," + part(largePixels), 413},
		{"too wide", "user", part(wide), 413},
		{"too many decoded bytes", "user", part("data:image/png;base64," + base64.StdEncoding.EncodeToString(make([]byte, maxImageBytes+1))), 413},
	}
	for _, x := range cases {
		t.Run(x.name, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(fmt.Sprintf(`{"model":"test","messages":[{"role":%q,"content":[%s]}]}`, x.role, x.parts)))
			req.Header.Set("Content-Type", "application/json")
			res := httptest.NewRecorder()
			g.ServeHTTP(res, req)
			if res.Code != x.code {
				t.Fatalf("got %d, want %d: %s", res.Code, x.code, res.Body)
			}
		})
	}
	if calls.Load() != 1 {
		t.Fatalf("expected one upstream request, got %d", calls.Load())
	}
}
