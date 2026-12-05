package main

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

func guidelinesDocument() string {
	blocks := []string{
		bold.Render("Who to label:") + " Judge the speaker’s emotion from the text. “She was furious. I took notes.” → No target emotion.",
		bold.Render("Anger:") + " Irritation, frustration, or hostility\n“I’m fed up with this.”",
		bold.Render("Fear:") + " Worry, anxiety, or alarm\n“I’m worried they’ll come back.”",
		bold.Render("Joy:") + " Happiness, delight, or pleased relief\n“I’m so glad we made it!”",
		bold.Render("Sadness:") + " Sorrow, grief, or disappointment\n“I’m gutted we lost.”",
		bold.Render("Surprise:") + " A reaction to something unexpected\n“I couldn’t believe it was open!”",
		bold.Render("Select every emotion the text supports.") + " “I’m thrilled we won, but nervous about the final.” → Joy + Fear.",
		bold.Render("Look for a cue in the wording or tone.") + " A bad event alone doesn’t establish an emotion. “My train was canceled.” → No target emotion.",
		bold.Render("Read sarcasm in context.") + " “Great, it broke again.” → Anger.",
		bold.Render("Flag real ambiguity.") + " “I couldn’t stop shaking.” could signal fear, excitement, or cold. Submit your best-effort answer and mark Needs review. Needs review is available during live annotation.",
	}
	return strings.Join(blocks, "\n\n")
}

// Show only whole paragraphs, so a partially visible example is never misleading.
func (m *app) guidelinesPreview(width, height int) []string {
	if height < 4 {
		return nil
	}
	blocks := strings.Split(m.guidelines.content, "\n\n")
	var lines []string
	for i, block := range blocks {
		wrapped := strings.Split(ansi.Wrap(block, width, ""), "\n")
		needed := len(wrapped)
		if i > 0 {
			needed++ // separate paragraphs
		}
		if i < len(blocks)-1 {
			needed++ // reserve the full-guide hint
		}
		if len(lines)+needed > height {
			if len(lines) > 0 {
				lines = append(lines, hint("g", "Full guidelines"))
			}
			break
		}
		if i > 0 {
			lines = append(lines, "")
		}
		lines = append(lines, wrapped...)
	}
	return lines
}
