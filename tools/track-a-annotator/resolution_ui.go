package main

import (
	"fmt"
	"strings"

	"github.com/charmbracelet/x/ansi"
)

func newResolutionApp(session *resolutionSession) *app {
	m := newTerminalApp()
	m.resolution = session
	m.decisionFocus = annotatorA
	if session.complete() {
		m.show(resolutionDoneScreen)
	} else {
		m.show(resolutionScreen)
	}
	m.render()
	return m
}

func (m *app) resolutionKey(key string) {
	switch key {
	case "e":
		m.documentReturn = m.screen
		m.screen = resolutionExplanationScreen
	case "t":
		m.toggleTranslation()
	case "tab", "shift+tab":
		m.controls.reading = !m.controls.reading
	case "pgup", "pgdown":
		m.body.scroll(key)
	case "up", "down", "home", "end":
		if m.controls.reading {
			m.body.scroll(key)
			return
		}
		switch key {
		case "up":
			m.decisionFocus = max(annotatorA, m.decisionFocus-1)
		case "down":
			m.decisionFocus = min(aiAssessment, m.decisionFocus+1)
		case "home":
			m.decisionFocus = annotatorA
		case "end":
			m.decisionFocus = aiAssessment
		}
	case "space":
		if !m.controls.reading {
			m.decision = m.decisionFocus
			if m.notice.warning {
				m.clearNotice()
			}
		}
	}
}

func (m *app) submitResolution() {
	if m.decision == noDecision {
		m.setNotice("Choose one assessment with Space.", true)
		return
	}
	if err := m.resolution.submit(m.decision); err != nil {
		m.setNotice(fmt.Sprintf("Could not save your decision: %v", err), false)
		return
	}
	if m.resolution.complete() {
		m.show(resolutionDoneScreen)
	} else {
		m.show(resolutionScreen)
	}
}

func (m *app) resolutionWorkspace(width, height int) []string {
	const heading = "Assessments (! Needs review)"
	title := m.sampleTitle("Summary")
	if width >= 100 && height >= 8 {
		rightWidth := max(38, width/3)
		leftWidth := width - rightWidth - 1
		contentWidth := rightWidth - 4
		options := m.resolutionOptions(contentWidth)
		options = append(options, hint("e", "AI explanation"))
		explanation := strings.Split(ansi.Wrap(m.aiExplanation.content, min(80, contentWidth), ""), "\n")
		available := height - 2 - len(options)
		if len(explanation) > available {
			explanation = append(explanation[:available-1], muted.Render("…"))
		}
		options = append(options, explanation...)
		text := m.glyphs.panel(title, leftWidth, height, m.controls.reading,
			m.readingPane(leftWidth-4, height-2))
		optionsPane := m.glyphs.panel(heading, rightWidth, height, !m.controls.reading, options)
		return joinPanes(text, optionsPane, leftWidth)
	}
	options := append([]string{m.glyphs.paneTitle(heading, width, !m.controls.reading)}, m.resolutionOptions(width)...)
	options = append(options, hint("e", "AI explanation"))
	text := append([]string{m.glyphs.paneTitle(title, width, m.controls.reading)},
		m.readingPane(width, max(1, height-len(options)-1))...)
	return append(text, options...)
}

func (m *app) resolutionOptions(width int) []string {
	item := m.resolution.current()
	names := [...]string{"A", "B", "AI"}
	lines := make([]string, len(names))
	for i, name := range names {
		source := annotatorA + decisionSource(i)
		a := item.assessment(source)
		marker := "( ) "
		if m.decision == source {
			marker = "(*) "
		}
		prefix := marker + name + ": "
		suffix := ""
		if a.needsReview {
			suffix = " !"
		}
		text := a.answer.description()
		if ansi.StringWidth(prefix+text+suffix)+2 > width {
			shortNames := [...]string{"Ang", "Fear", "Joy", "Sad", "Surp"}
			var positive []string
			for j, short := range shortNames {
				if a.answer.has(j) {
					positive = append(positive, short)
				}
			}
			text = strings.Join(positive, ",")
		}
		label := prefix + text + suffix
		if !m.controls.reading && m.decisionFocus == source {
			lines[i] = "> " + focused.Render(label)
		} else {
			lines[i] = "  " + label
		}
	}
	return lines
}
