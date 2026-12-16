package llm

import (
	"encoding/json"
	"log"
	"net/http"
	"net/url"
	"os"
	"strings"
)

// Anthropic reports a safety-classifier decline as HTTP 200 with stop_reason
// "refusal", so error-based failover never sees it. With "fallbacks" the API
// re-runs the declined request on another model inside the same call.
const (
	refusalFallbackEnv     = "ARTEX_ANTHROPIC_REFUSAL_FALLBACK"
	defaultRefusalFallback = "claude-opus-4-8"
	refusalFallbackBeta    = "server-side-fallback-2026-07-01"
)

type anthropicFallback struct {
	Model string `json:"model"`
}

// refusalFallback returns the model to retry refused requests on, or "" when
// the parameter must not be sent. Only the first-party API accepts it, and only
// for models that list the fallback as a permitted target; others answer 400.
func (p *anthropicProvider) refusalFallback() string {
	u, err := url.Parse(p.cfg.BaseURL)
	if err != nil || u.Hostname() != "api.anthropic.com" {
		return ""
	}
	supported := false
	for _, prefix := range []string{"claude-opus-5", "claude-fable-5", "claude-mythos-5"} {
		supported = supported || strings.HasPrefix(p.cfg.Model, prefix)
	}
	if !supported {
		return ""
	}
	switch m := strings.TrimSpace(os.Getenv(refusalFallbackEnv)); m {
	case "":
		return defaultRefusalFallback
	case "0", p.cfg.Model:
		return ""
	default:
		return m
	}
}

func (p *anthropicProvider) setRefusalFallbackBeta(r *http.Request) {
	if p.refusalFallback() != "" {
		r.Header.Add("anthropic-beta", refusalFallbackBeta)
	}
}

type fallbackBlock struct {
	Type string `json:"type"`
	From struct {
		Model string `json:"model"`
	} `json:"from"`
	To struct {
		Model string `json:"model"`
	} `json:"to"`
}

// parseFallbackFrame recognizes the content block that marks a model switch.
func parseFallbackFrame(data string) (from, to string, ok bool) {
	var f struct {
		Type         string        `json:"type"`
		ContentBlock fallbackBlock `json:"content_block"`
	}
	if json.Unmarshal([]byte(data), &f) != nil || f.Type != "content_block_start" || f.ContentBlock.Type != "fallback" {
		return "", "", false
	}
	return f.ContentBlock.From.Model, f.ContentBlock.To.Model, true
}

func fallbackBlocks(raw []byte) []fallbackBlock {
	var r struct {
		Content []fallbackBlock `json:"content"`
	}
	if json.Unmarshal(raw, &r) != nil {
		return nil
	}
	var out []fallbackBlock
	for _, b := range r.Content {
		if b.Type == "fallback" {
			out = append(out, b)
		}
	}
	return out
}

func logRefusalFallback(from, to string) {
	log.Printf("[llm] provider refusal: %s declined, %s continued", from, to)
}

// toolHold delays everything from the first tool_use on until the response
// ends. The harness runs a tool as soon as the next block starts, but a tool_use
// from a declined attempt may be cut short and must be neither run nor replayed.
type toolHold struct {
	on     bool
	events []StreamEvent
}

func (h *toolHold) push(ev StreamEvent, yield func(StreamEvent, error) bool) bool {
	if !h.on {
		return yield(ev, nil)
	}
	switch {
	case ev.Type == SEMessageDelta || ev.Type == SEMessageStop:
		if ev.StopReason == "refusal" {
			h.discardTools()
		}
		return h.flush(yield) && yield(ev, nil)
	case len(h.events) > 0 || ev.Type == SEToolUseStart:
		h.events = append(h.events, ev)
		return true
	}
	return yield(ev, nil)
}

func (h *toolHold) flush(yield func(StreamEvent, error) bool) bool {
	events := h.events
	h.events = nil
	for _, ev := range events {
		if !yield(ev, nil) {
			return false
		}
	}
	return true
}

// discardTools drops held tool calls and thinking; text stays, because the
// fallback model continues from it.
func (h *toolHold) discardTools() {
	var kept []StreamEvent
	for _, ev := range h.events {
		if ev.Type == SETextDelta {
			kept = append(kept, ev)
		}
	}
	h.events = kept
}
