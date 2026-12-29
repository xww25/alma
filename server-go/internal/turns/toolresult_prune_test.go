package turns

import (
	"fmt"
	"strings"
	"testing"

	"github.com/yetone/alma/server-go/ai"
	"github.com/yetone/alma/server-go/ai/provider"
)

func toolResultMsg(id, toolName string, size int) ai.ModelMessage {
	return ai.ModelMessage{
		Role: "tool",
		Parts: []ai.ModelPart{{
			Type:       "tool-result",
			ToolCallID: id,
			ToolName:   toolName,
			Output:     &provider.ToolResultOutput{Type: "text", Value: strings.Repeat("x", size)},
		}},
	}
}

func assistantCallMsg(id string) ai.ModelMessage {
	return ai.ModelMessage{
		Role: "assistant",
		Parts: []ai.ModelPart{{
			Type:       "tool-call",
			ToolCallID: id,
			ToolName:   "Bash",
			Input:      map[string]any{"command": "ls"},
		}},
	}
}

// historyWithResults builds a user/assistant/tool history with n tool results
// of the given size, mirroring a long tool-heavy turn.
func historyWithResults(n, size int) []ai.ModelMessage {
	msgs := []ai.ModelMessage{{Role: "user", Content: "go"}}
	for i := 0; i < n; i++ {
		id := fmt.Sprintf("call_%d", i)
		msgs = append(msgs, assistantCallMsg(id), toolResultMsg(id, "Bash", size))
	}
	return msgs
}

func TestPruneStaleToolResultsKeepsRecentVerbatim(t *testing.T) {
	const n = 10
	msgs := historyWithResults(n, 2000)
	out := pruneStaleToolResults(msgs)

	if len(out) != len(msgs) {
		t.Fatalf("message count changed: %d -> %d", len(msgs), len(out))
	}
	// The 4 oldest results (n - keepRecent) become placeholders, the last 6
	// stay verbatim.
	var resultIdx []int
	for i := range out {
		for _, p := range out[i].Parts {
			if p.Type == "tool-result" {
				resultIdx = append(resultIdx, i)
			}
		}
	}
	if len(resultIdx) != n {
		t.Fatalf("tool results lost: %d -> %d", n, len(resultIdx))
	}
	pruned, kept := 0, 0
	for k, idx := range resultIdx {
		p := out[idx].Parts[0]
		if k < n-toolPruneKeepRecent {
			if got := p.Output.Value.(string); got != toolPruneNote("Bash", 2000) {
				t.Errorf("result %d not pruned: %.60q", k, got)
			}
			pruned++
		} else {
			if got := p.Output.Value.(string); len(got) != 2000 {
				t.Errorf("recent result %d was pruned (len %d)", k, len(got))
			}
			kept++
		}
	}
	if pruned != n-toolPruneKeepRecent || kept != toolPruneKeepRecent {
		t.Errorf("pruned=%d kept=%d, want %d/%d", pruned, kept, n-toolPruneKeepRecent, toolPruneKeepRecent)
	}
}

func TestPruneStaleToolResultsDoesNotMutateInput(t *testing.T) {
	msgs := historyWithResults(9, 1000)
	// msgs[2] is the first tool-result message (after the user + assistant call).
	before := msgs[2].Parts[0].Output.Value.(string)
	_ = pruneStaleToolResults(msgs)
	if got := msgs[2].Parts[0].Output.Value.(string); got != before {
		t.Fatal("input message was mutated")
	}
}

func TestPruneStaleToolResultsLeavesSmallOutputs(t *testing.T) {
	// Below toolPruneMinChars: replaced by a placeholder that is nearly as
	// long, so it is not worth touching.
	msgs := historyWithResults(9, toolPruneMinChars-1)
	out := pruneStaleToolResults(msgs)
	for i := range out {
		for _, p := range out[i].Parts {
			if p.Type == "tool-result" {
				if got := p.Output.Value.(string); len(got) != toolPruneMinChars-1 {
					t.Fatalf("small result was rewritten: %.40q", got)
				}
			}
		}
	}
}

func TestPruneStaleToolResultsNoChangeReturnsSameSlice(t *testing.T) {
	msgs := historyWithResults(toolPruneKeepRecent, 5000)
	out := pruneStaleToolResults(msgs)
	if len(out) == 0 || &out[0] != &msgs[0] {
		t.Fatal("expected the input slice back when nothing is old enough to prune")
	}
}

func TestPruneStaleToolResultsIdempotent(t *testing.T) {
	msgs := historyWithResults(12, 800)
	once := pruneStaleToolResults(msgs)
	twice := pruneStaleToolResults(once)
	if len(once) != len(twice) {
		t.Fatalf("length changed on second prune")
	}
	for i := range once {
		for j := range once[i].Parts {
			a, b := once[i].Parts[j], twice[i].Parts[j]
			if a.Type == "tool-result" {
				if a.Output.Value != b.Output.Value {
					t.Fatalf("prune is not idempotent at message %d part %d", i, j)
				}
			}
		}
	}
}

// Appending a new tool result must not rewrite anything before the previous
// boundary: the prompt prefix stays byte-stable so provider prompt caching is
// preserved (issue #670).
func TestPruneStaleToolResultsPrefixStableAcrossAppend(t *testing.T) {
	msgs := historyWithResults(10, 900)
	first := pruneStaleToolResults(msgs)

	// Next step: model called the tool again.
	grown := append(append([]ai.ModelMessage(nil), msgs...),
		assistantCallMsg("call_extra"),
		toolResultMsg("call_extra", "Bash", 900),
	)
	second := pruneStaleToolResults(grown)

	// Every message before the last tool result that changed in the first
	// pass must be identical in the second pass.
	changedAt := -1
	for i := range msgs {
		diff := false
		for j := range msgs[i].Parts {
			if msgs[i].Parts[j].Type != "tool-result" {
				continue
			}
			if msgs[i].Parts[j].Output.Value != first[i].Parts[j].Output.Value {
				diff = true
			}
		}
		if diff {
			changedAt = i
		}
	}
	if changedAt < 0 {
		t.Fatal("first pass changed nothing")
	}
	for i := 0; i <= changedAt; i++ {
		if len(first[i].Parts) != len(second[i].Parts) {
			t.Fatalf("message %d shape changed", i)
		}
		for j := range first[i].Parts {
			a, b := first[i].Parts[j], second[i].Parts[j]
			if a.Type == "tool-result" && a.Output.Value != b.Output.Value {
				t.Fatalf("prefix not stable at message %d part %d", i, j)
			}
		}
	}
}

func TestPruneStaleToolResultsNonTextOutputUntouched(t *testing.T) {
	msgs := historyWithResults(9, 1000)
	// Structured output (not a plain string) must be left alone.
	msgs[2].Parts[0].Output = &provider.ToolResultOutput{
		Type:  "json",
		Value: map[string]any{"rows": strings.Repeat("y", 2000)},
	}
	out := pruneStaleToolResults(msgs)
	if _, ok := out[2].Parts[0].Output.Value.(map[string]any); !ok {
		t.Fatalf("structured tool output was rewritten to %T", out[2].Parts[0].Output.Value)
	}
}
