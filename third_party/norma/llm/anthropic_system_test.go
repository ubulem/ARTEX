package llm

import (
	"encoding/json"
	"testing"
)

func TestBuildAnthropicSystemCacheBoundary(t *testing.T) {
	sys := []string{"a", "b", "c"}

	cases := []struct {
		name       string
		boundary   int
		wantBlocks int
		wantCached []bool // per-block: has cache_control
	}{
		{"no boundary (0) → single uncached", 0, 1, []bool{false}},
		{"negative → single uncached", -1, 1, []bool{false}},
		{"mid split → cached prefix + dynamic tail", 2, 2, []bool{true, false}},
		{"boundary == len → whole thing cached", 3, 1, []bool{true}},
		{"boundary > len → whole thing cached", 5, 1, []bool{true}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			blocks := buildAnthropicSystem(CompletionRequest{System: sys, DynamicBoundary: c.boundary})
			if len(blocks) != c.wantBlocks {
				t.Fatalf("blocks=%d want %d", len(blocks), c.wantBlocks)
			}
			for i, wantCached := range c.wantCached {
				gotCached := blocks[i].CacheControl != nil
				if gotCached != wantCached {
					t.Fatalf("block %d cached=%v want %v", i, gotCached, wantCached)
				}
			}
		})
	}
}

func TestAnthropicBodyHasAutomaticCache(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "m"}}
	raw, err := p.buildBody(CompletionRequest{System: []string{"s"}, DynamicBoundary: 1, Messages: []Message{UserText("hi")}}, true)
	if err != nil {
		t.Fatal(err)
	}
	var body struct {
		CacheControl map[string]any `json:"cache_control"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if body.CacheControl["type"] != "ephemeral" {
		t.Fatalf("top-level cache_control=%v, want ephemeral", body.CacheControl)
	}
}
