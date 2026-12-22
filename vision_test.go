package main

import (
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"image"
	"image/jpeg"
	"image/png"
	"math/rand"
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

// pngHeader declares dimensions without pixel data, which is all the gateway reads.
func pngHeader(width, height uint32) string {
	ihdr := append([]byte("IHDR"), binary.BigEndian.AppendUint32(binary.BigEndian.AppendUint32(nil, width), height)...)
	ihdr = append(ihdr, 8, 2, 0, 0, 0)
	data := append([]byte("\x89PNG\r\n\x1a\n\x00\x00\x00\r"), ihdr...)
	data = binary.BigEndian.AppendUint32(data, crc32.ChecksumIEEE(ihdr))
	return "data:image/png;base64," + base64.StdEncoding.EncodeToString(data)
}

func TestLargePhotoSizedImagesAreAccepted(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 1200, 900)) // noise: about 3 MB as PNG
	rand.New(rand.NewSource(1)).Read(img.Pix)
	var out bytes.Buffer
	if err := png.Encode(&out, img); err != nil || out.Len() < 2_700_000 {
		t.Fatalf("fixture is %d bytes, %v", out.Len(), err)
	}
	uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(out.Bytes())
	if _, err := inlineImagePixels(uri); err != nil {
		t.Fatal(err)
	}
	if n, err := inlineImagePixels(pngHeader(8000, 6000)); err != nil || n != 48_000_000 {
		t.Fatalf("48 MP camera image: %d, %v", n, err)
	}
	if maxVisionBody > 30_000_000 || base64.StdEncoding.EncodedLen(maxImageBytes) > maxVisionBody {
		t.Fatal("image limits do not fit Runpod's 30 MB request limit")
	}
}

func TestVisionGatewayForwardsOnlyValidatedInlineImages(t *testing.T) {
	pngURI := testImage(t, "png", 64, 64)
	jpegURI := testImage(t, "jpeg", 32, 32)
	largest := pngHeader(8192, 8192)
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
		{"too many", "user", strings.TrimSuffix(strings.Repeat(part(pngURI)+",", maxImages+1), ","), 413},
		{"combined pixels", "user", part(largest) + "," + part(largest) + "," + part(pngURI), 413},
		{"too many pixels", "user", part(pngHeader(8193, 8192)), 413},
		{"too wide", "user", part(pngHeader(maxImageSide+1, 1)), 413},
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
