package turns

import (
	"encoding/json"
	"fmt"

	"github.com/yetone/alma/server-go/ai"
	"github.com/yetone/alma/server-go/ai/provider"
)

// Per-request pruning of stale tool results.
//
// Mid-turn compaction (compaction.go / internal/compaction) only runs when the
// context crosses the auto-compact threshold. Between two compactions every
// historical tool result is re-sent verbatim on every step, which is where
// most of the prompt budget goes in long tool-heavy turns: in a measured Alma
// thread 82.8% of all characters were tool results (343k of 414k), and most of
// them were outputs the model never needs to read again.
//
// pruneStaleToolResults keeps the most recent tool results intact and replaces
// older, large ones with a short fixed placeholder, mirroring Anthropic's
// context editing (context_management.clear_tool_uses_20250919: keep, and
// clearing older tool results) and Claude Code's clearing of old tool results.
//
// The rewrite is a pure function of the message list — no hidden state — so it
// is idempotent: running it twice yields the same messages. When the model
// appends a new tool result, only the one result at the keep boundary moves
// from verbatim to placeholder; everything before it stays byte-identical, so
// the provider's cached prompt prefix survives.
const (
	// toolPruneKeepRecent is how many of the most recent tool-result parts
	// stay verbatim.
	toolPruneKeepRecent = 6
	// toolPruneMinChars is the minimum size of a tool output to be worth
	// replacing. Smaller outputs are left alone: the placeholder has a fixed
	// cost and covering a tiny result saves nothing.
	toolPruneMinChars = 400
)

// toolPruneNote is the placeholder that replaces a pruned tool result. It only
// depends on the tool name and the original size, so it is reproducible from
// the message list alone.
func toolPruneNote(toolName string, chars int) string {
	if toolName == "" {
		toolName = "tool"
	}
	return fmt.Sprintf("[Older %s output elided to save context: %d chars. Run the tool again for a current result.]", toolName, chars)
}

// toolResultText returns the textual payload of a tool-result output. Only
// string outputs are prunable; structured content (arrays, provider shapes)
// is left untouched to keep the rewrite safe.
func toolResultText(out *provider.ToolResultOutput) (string, bool) {
	if out == nil {
		return "", false
	}
	if s, ok := out.Value.(string); ok {
		return s, true
	}
	return "", false
}

// pruneStaleToolResults rewrites the messages so that all but the most recent
// toolPruneKeepRecent tool-result parts are replaced by a short placeholder.
// It returns a new slice; the input is not modified. When nothing is eligible
// it returns the input slice unchanged so callers can detect "no change".
func pruneStaleToolResults(messages []ai.ModelMessage) []ai.ModelMessage {
	type loc struct{ msg, part int }
	var locs []loc
	for i := range messages {
		for j := range messages[i].Parts {
			p := &messages[i].Parts[j]
			if p.Type == "tool-result" && p.Output != nil {
				locs = append(locs, loc{msg: i, part: j})
			}
		}
	}
	if len(locs) <= toolPruneKeepRecent {
		return messages
	}
	cutoff := len(locs) - toolPruneKeepRecent

	var out []ai.ModelMessage
	copiedParts := map[int]bool{}
	changed := false
	for _, l := range locs[:cutoff] {
		part := &messages[l.msg].Parts[l.part]
		text, ok := toolResultText(part.Output)
		if !ok || len(text) < toolPruneMinChars {
			continue
		}
		if out == nil {
			out = append([]ai.ModelMessage(nil), messages...)
		}
		if !copiedParts[l.msg] {
			out[l.msg].Parts = append([]ai.ModelPart(nil), messages[l.msg].Parts...)
			copiedParts[l.msg] = true
		}
		replacement := *out[l.msg].Parts[l.part].Output
		replacement.Type = "text"
		replacement.Value = toolPruneNote(part.ToolName, len(text))
		out[l.msg].Parts[l.part].Output = &replacement
		changed = true
	}
	if !changed {
		return messages
	}
	return out
}

// toolInputNote is the placeholder input that replaces a pruned tool call
// (Anthropic's context editing calls the same idea clear_tool_inputs). Tool
// call arguments are re-sent on every step too, and a large run_script/Bash
// argument is just as expensive as the result it produced; the recent ones
// stay intact because the model may still be reasoning about them.
func toolInputNote(chars int) map[string]any {
	return map[string]any{
		"_elided": fmt.Sprintf("older tool input elided to save context: %d chars", chars),
	}
}

func toolInputSize(input any) int {
	b, err := json.Marshal(input)
	if err != nil {
		return 0
	}
	return len(b)
}

// pruneStaleToolInputs keeps the most recent toolPruneKeepRecent tool-call
// inputs verbatim and replaces older, large ones with a short map. It is the
// input-side counterpart of pruneStaleToolResults: same keep window, same
// minChars threshold, same pure-function / idempotent guarantee.
func pruneStaleToolInputs(messages []ai.ModelMessage) []ai.ModelMessage {
	type loc struct{ msg, part int }
	var locs []loc
	for i := range messages {
		for j := range messages[i].Parts {
			if messages[i].Parts[j].Type == "tool-call" {
				locs = append(locs, loc{msg: i, part: j})
			}
		}
	}
	if len(locs) <= toolPruneKeepRecent {
		return messages
	}
	cutoff := len(locs) - toolPruneKeepRecent

	var out []ai.ModelMessage
	copiedParts := map[int]bool{}
	changed := false
	for _, l := range locs[:cutoff] {
		part := &messages[l.msg].Parts[l.part]
		if part.Input == nil {
			continue
		}
		n := toolInputSize(part.Input)
		if n < toolPruneMinChars {
			continue
		}
		if out == nil {
			out = append([]ai.ModelMessage(nil), messages...)
		}
		if !copiedParts[l.msg] {
			out[l.msg].Parts = append([]ai.ModelPart(nil), messages[l.msg].Parts...)
			copiedParts[l.msg] = true
		}
		out[l.msg].Parts[l.part].Input = toolInputNote(n)
		changed = true
	}
	if !changed {
		return messages
	}
	return out
}
