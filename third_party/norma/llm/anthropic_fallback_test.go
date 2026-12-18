package llm

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func fallbackProvider(t *testing.T, cfg Config, response string) (Provider, *http.Request, *map[string]any) {
	t.Helper()
	seen, body := &http.Request{}, &map[string]any{}
	cfg.Format, cfg.APIKey = FormatAnthropic, "k"
	cfg.HTTPClient = &http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		raw, _ := io.ReadAll(r.Body)
		if err := json.Unmarshal(raw, body); err != nil {
			t.Error(err)
		}
		*seen = *r
		return &http.Response{StatusCode: 200, Header: http.Header{}, Body: io.NopCloser(strings.NewReader(response)), Request: r}, nil
	})}
	p, err := NewProvider(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return p, seen, body
}

func sseFrames(frames ...string) string {
	return "data: " + strings.Join(frames, "\n\ndata: ") + "\n\n"
}

func TestRefusalFallbackRequest(t *testing.T) {
	const official = "https://api.anthropic.com"
	for _, tc := range []struct{ name, base, model, env, want string }{
		{"default", official, "claude-opus-5-5", "", "claude-opus-4-8"},
		{"override", official, "claude-opus-5-5", "claude-opus-5", "claude-opus-5"},
		{"off", official, "claude-opus-5-5", "0", ""},
		{"fallback model itself", official, "claude-opus-4-8", "", ""},
		{"haiku", official, "claude-haiku-5-5", "", ""},
		{"gateway", "https://gateway.example", "claude-opus-5-5", "", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(refusalFallbackEnv, tc.env)
			p, r, body := fallbackProvider(t, Config{BaseURL: tc.base, Model: tc.model}, `{"content":[],"stop_reason":"end_turn"}`)
			if _, _, _, err := p.Complete(context.Background(), CompletionRequest{Messages: []Message{UserText("hi")}}); err != nil {
				t.Fatal(err)
			}
			got := ""
			if list, _ := (*body)["fallbacks"].([]any); len(list) == 1 {
				got, _ = list[0].(map[string]any)["model"].(string)
			}
			if got != tc.want {
				t.Fatalf("fallbacks = %v, want %q", (*body)["fallbacks"], tc.want)
			}
			if beta := r.Header.Get("anthropic-beta"); (beta == refusalFallbackBeta) != (tc.want != "") {
				t.Fatalf("anthropic-beta = %q", beta)
			}
		})
	}
}

func streamMessage(t *testing.T, frames ...string) (Message, string) {
	t.Helper()
	t.Setenv(refusalFallbackEnv, "")
	p, _, _ := fallbackProvider(t, Config{BaseURL: "https://api.anthropic.com", Model: "claude-opus-5-5"}, sseFrames(frames...))
	acc := NewAccumulator()
	for ev, err := range p.Stream(context.Background(), CompletionRequest{Messages: []Message{UserText("hi")}}) {
		if err != nil {
			t.Fatal(err)
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason
}

const (
	textFrame     = `{"type":"content_block_delta","delta":{"type":"text_delta","text":"looking"}}`
	cutToolFrame  = `{"type":"content_block_start","content_block":{"type":"tool_use","id":"cut","name":"Bash"}}`
	cutInputFrame = `{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"comm"}}`
	fallbackFrame = `{"type":"content_block_start","content_block":{"type":"fallback","from":{"model":"claude-opus-5-5"},"to":{"model":"claude-opus-4-8"}}}`
	toolFrame     = `{"type":"content_block_start","content_block":{"type":"tool_use","id":"ok","name":"Bash"}}`
	inputFrame    = `{"type":"content_block_delta","delta":{"type":"input_json_delta","partial_json":"{\"command\":\"ls\"}"}}`
	stopFrame     = `{"type":"message_stop"}`
)

func TestRefusalFallbackMidStreamDropsDeclinedToolCall(t *testing.T) {
	msg, stop := streamMessage(t, textFrame, cutToolFrame, cutInputFrame, fallbackFrame, toolFrame, inputFrame,
		`{"type":"message_delta","delta":{"stop_reason":"tool_use"}}`, stopFrame)
	if stop != "tool_use" || len(msg.Content) != 2 || msg.Content[0].Text != "looking" ||
		msg.Content[1].ID != "ok" || string(msg.Content[1].Input) != `{"command":"ls"}` {
		t.Fatalf("stop=%q content=%+v", stop, msg.Content)
	}
}

func TestRefusalByWholeChainDropsCutToolCall(t *testing.T) {
	msg, stop := streamMessage(t, textFrame, cutToolFrame, cutInputFrame,
		`{"type":"message_delta","delta":{"stop_reason":"refusal"}}`, stopFrame)
	if stop != "refusal" || len(msg.Content) != 1 || msg.Content[0].Text != "looking" {
		t.Fatalf("stop=%q content=%+v", stop, msg.Content)
	}
}
