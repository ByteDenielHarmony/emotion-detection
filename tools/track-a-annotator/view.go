package main

import (
	"fmt"
	"os"
	"strconv"
	"strings"
	"unicode"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"
)

var (
	bold        = lipgloss.NewStyle().Bold(true)
	muted       = lipgloss.NewStyle().Faint(true)
	focused     = lipgloss.NewStyle().Reverse(true)
	actionStyle = bold.Foreground(lipgloss.Color("6"))
	success     = bold.Foreground(lipgloss.Color("2"))
	warning     = bold.Foreground(lipgloss.Color("3"))
	failure     = bold.Foreground(lipgloss.Color("1"))
)

type uiGlyphs struct {
	horizontal, progress, vertical string
	tl, tr, bl, br                 string
	up, down, both, track, thumb   string
}

func terminalGlyphs() uiGlyphs {
	for _, key := range []string{"LC_ALL", "LC_CTYPE", "LANG"} {
		if locale := strings.ToLower(os.Getenv(key)); locale != "" {
			if !strings.Contains(locale, "utf") {
				return uiGlyphs{"-", "=", "|", "+", "+", "+", "+", "^", "v", ":", "|", "#"}
			}
			break
		}
	}
	return uiGlyphs{"─", "━", "│", "┌", "┐", "└", "┘", "↑", "↓", "↕", "│", "┃"}
}

func pad(line string, width int) string {
	return line + strings.Repeat(" ", max(0, width-ansi.StringWidth(line)))
}

func center(line string, width int) string {
	return strings.Repeat(" ", max(0, (width-ansi.StringWidth(line))/2)) + line
}

func fillLines(lines []string, height int) []string {
	if len(lines) < height {
		return append(lines, make([]string, height-len(lines))...)
	}
	return lines[:height]
}

func centerBlock(lines []string, height int) []string {
	top := max(0, (height-len(lines))/2)
	return fillLines(append(make([]string, top), lines...), height)
}

func (g uiGlyphs) rule(width int) string {
	return muted.Render(strings.Repeat(g.horizontal, max(0, width)))
}

func paneLabel(title string, active bool) string {
	if active {
		return actionStyle.Render("> " + title)
	}
	return bold.Render(title)
}

func (g uiGlyphs) paneTitle(title string, width int, active bool) string {
	label := paneLabel(title, active)
	return label + " " + g.rule(width-ansi.StringWidth(label)-1)
}

func (g uiGlyphs) panel(title string, width, height int, active bool, content []string) []string {
	var top string
	if title == "" {
		top = g.tl + g.rule(width-2) + g.tr
	} else {
		label := paneLabel(title, active)
		top = g.tl + g.horizontal + " " + label + " " + g.rule(width-5-ansi.StringWidth(label)) + g.tr
	}
	lines := []string{top}
	for _, line := range fillLines(content, height-2) {
		lines = append(lines, g.vertical+" "+pad(line, width-4)+" "+g.vertical)
	}
	return append(lines, g.bl+g.rule(width-2)+g.br)
}

func hint(key, action string) string { return bold.Render(key) + " " + action }

func hintRows(width int, hints ...string) []string {
	var lines []string
	var current string
	for _, entry := range hints {
		if current == "" {
			current = entry
		} else if ansi.StringWidth(current)+ansi.StringWidth(entry)+2 <= width {
			current += "  " + entry
		} else {
			lines = append(lines, current)
			current = entry
		}
	}
	return append(lines, current)
}

func (m *app) render() {
	if m.tooSmall() {
		m.renderFallback()
		return
	}
	header := m.header()
	footer := m.footer(false)
	notices := m.noticeLines()
	var context []string
	if m.screen == practiceScreen && m.width >= 55 && m.height >= 22 {
		context = []string{muted.Render("Feedback is provided at the end of each round.")}
	}
	height := m.height - len(header) - len(notices) - len(footer) - len(context)
	width := m.width
	var content []string
	var cursor *tea.Cursor
	switch m.screen {
	case practiceScreen, liveScreen:
		content = m.workspace(width, height)
	case resolutionScreen:
		content = m.resolutionWorkspace(width, height)
	case reviewScreen:
		content = m.document(&m.body, width, height)
	case exampleScreen:
		content = m.document(&m.examples, width, height)
	case guidelinesScreen:
		content = m.document(m.currentGuidelines(), width, height)
	case resolutionExplanationScreen:
		content = m.document(&m.aiExplanation, width, height)
	case nameScreen:
		content, cursor = m.nameView(width, height)
	case practiceDoneScreen, readyScreen:
		content = m.transition(width, height)
	case doneScreen, resolutionDoneScreen:
		bodyWidth := min(96, width-4)
		m.body.wrapTo(bodyWidth - 2)
		if len(m.body.lines) > height {
			scrollFooter := m.footer(true)
			height -= len(scrollFooter) - len(footer)
			footer = scrollFooter
		}
		m.body.size(bodyWidth-2, height)
		content = m.body.view(min(height, len(m.body.lines)), m.glyphs)
		for i, line := range content {
			content[i] = strings.Repeat(" ", (width-bodyWidth)/2) + line
		}
		content = centerBlock(content, height)
	}
	if cursor != nil {
		cursor.Y += len(header)
	}
	lines := append(header, content...)
	lines = append(lines, context...)
	lines = append(lines, notices...)
	lines = append(lines, footer...)
	m.view = tea.NewView(strings.Join(lines, "\n"))
	m.view.AltScreen = true
	m.view.Cursor = cursor
}

func (m *app) renderFallback() {
	size := "36×14"
	if m.glyphs.horizontal == "-" {
		size = "36x14"
	}
	lines := []string{"Enlarge the terminal", "(minimum " + size + ")", "Ctrl+C: quit"}
	height, width := max(0, m.height), max(0, m.width)
	if height == 0 || width == 0 {
		m.view = tea.NewView("")
		m.view.AltScreen = true
		return
	}
	for i, line := range lines {
		lines[i] = center(ansi.Truncate(line, width, ""), width)
	}
	m.view = tea.NewView(strings.Join(centerBlock(lines, height), "\n"))
	m.view.AltScreen = true
}

func (m *app) roundName(compact bool) string {
	if m.practice.Round == 0 {
		// The exact number cannot be recovered from legacy practice state.
		return "Current round"
	}
	if compact {
		return fmt.Sprintf("R%d", m.practice.Round)
	}
	return fmt.Sprintf("Round %d", m.practice.Round)
}

func (m *app) header() []string {
	var name, detail string
	var submitted, total int
	compact := m.width < 60
	separator := " · "
	if m.glyphs.horizontal == "-" {
		separator = " / "
	}
	switch m.screen {
	case nameScreen:
		name = "Annotator setup"
	case practiceScreen:
		name = "Practice"
		submitted, total = len(m.practice.Answers), len(m.practice.Pending)
		detail = fmt.Sprintf("%s%sItem %d of %d", m.roundName(false), separator, submitted+1, total)
		if compact {
			detail = fmt.Sprintf("%s%sItem %d/%d", m.roundName(true), separator, submitted+1, total)
		}
	case reviewScreen:
		name, detail = "Round review", m.roundName(false)
	case exampleScreen:
		name, detail = "Worked examples", fmt.Sprintf("%d examples", len(m.pack.examples))
	case guidelinesScreen:
		name = "Annotation guidelines"
		if m.translated {
			name = "Рекомендации по разметке"
		}
	case resolutionScreen:
		name = "Resolve"
		submitted, total = len(m.resolution.choices), len(m.resolution.queue)
		detail = fmt.Sprintf("Review %d/%d", submitted+1, total)
	case resolutionExplanationScreen:
		name = "AI explanation"
	case resolutionDoneScreen:
		name = "Resolve"
	case practiceDoneScreen:
		name = "Practice"
	case readyScreen, liveScreen, doneScreen:
		name = "Live annotation"
		if m.screen == liveScreen {
			submitted, total = len(m.live.rows), len(m.live.order)
			detail = fmt.Sprintf("Summary %d of %d", submitted+1, total)
			if compact {
				name = "Live"
				detail = fmt.Sprintf("Summary %d/%d", submitted+1, total)
			}
		}
	}
	title := bold.Render("Track A / " + name)
	var lines []string
	if detail == "" {
		lines = []string{title}
	} else if ansi.StringWidth(title)+ansi.StringWidth(detail)+1 <= m.width {
		lines = []string{pad(title, m.width-ansi.StringWidth(detail)) + muted.Render(detail)}
	} else {
		lines = []string{title, muted.Render(detail)}
	}
	switch {
	case total > 0 && m.height >= 17:
		count := fmt.Sprintf("%d/%d submitted", submitted, total)
		meterWidth := m.width - ansi.StringWidth(count) - 2
		completed := meterWidth * submitted / total
		meter := strings.Repeat(m.glyphs.progress, completed) + m.glyphs.rule(meterWidth-completed)
		lines = append(lines, meter+"  "+muted.Render(count))
	case total == 0 || m.height >= 16:
		lines = append(lines, m.glyphs.rule(m.width))
	}
	if m.screen == reviewScreen {
		pending := len(m.retry.Pending)
		correct := len(m.feedback) - pending
		accuracy := float64(correct) * 100 / float64(len(m.feedback))
		lines = append(lines, hintRows(m.width,
			success.Render(fmt.Sprintf("Correct: %d", correct)),
			warning.Render(fmt.Sprintf("To retry: %d", pending)),
			fmt.Sprintf("Round accuracy: %.0f%%", accuracy),
		)...)
		if pending == 0 {
			lines = append(lines, success.Render("All practice items are complete."))
		}
	}
	return lines
}

func (m *app) footer(scrollCompletion bool) []string {
	width := m.width
	quit := hint("q", "Quit")
	var hints []string
	switch m.screen {
	case nameScreen:
		hints = []string{hint("Ctrl+C", "Quit")}
	case practiceScreen, liveScreen:
		if width < 60 || m.height < 18 {
			first := hint("Arrows", "Move") + " " + hint("Space", "Toggle") + " " + hint("Tab", "Pane")
			if m.controls.reading {
				first = hint("Arrows", "Scroll") + " " + hint("Home/End", "Jump") + " " + hint("Tab", "Pane")
			}
			second := hint("PgUp/Dn", "Text") + " " + hint("Enter", "Save")
			if m.screen == practiceScreen {
				second += " " + hint("e", "Ref")
			}
			return []string{first, second + " " + quit}
		}
		if m.controls.reading {
			hints = []string{hint("Up/Down", "Scroll"), hint("Home/End", "Jump")}
		} else {
			move := "Arrows"
			if width >= 100 {
				move = "Up/Down"
			}
			hints = []string{hint(move, "Navigate"), hint("Space", "Toggle"), hint("Home/End", "First/last")}
		}
		hints = append(hints, hint("Tab/Shift+Tab", "Switch pane"), hint("Enter", "Submit"), hint("PgUp/PgDn", "Scroll text"))
		if m.screen == practiceScreen {
			hints = append(hints, hint("e", "Worked examples"))
		}
	case reviewScreen:
		action := "Complete practice"
		if !m.retry.complete() {
			action = fmt.Sprintf("Begin retry round (%s)", practiceItemCount(len(m.retry.Pending)))
		}
		filter := "Show all"
		compactFilter := "All"
		if m.reviewAll {
			filter, compactFilter = "Show missed only", "Missed"
		}
		if width < 60 {
			return []string{hint("Enter", action),
				hint("Up/Dn", "Scroll") + "  " + hint("PgUp/Dn", "Page") + "  " + hint("f", compactFilter),
				hint("Home/End", "Jump") + "  " + hint("e", "Examples") + "  " + quit}
		}
		hints = []string{hint("Enter", action), hint("Up/Down", "Scroll"), hint("PgUp/PgDn", "Page"),
			hint("Home/End", "Jump"), hint("f", filter), hint("e", "Worked examples")}
	case exampleScreen:
		hints = []string{hint("Up/Down", "Scroll"), hint("PgUp/PgDn", "Page"),
			hint("Home/End", "Jump"), hint("e/Esc", "Back to practice")}
	case guidelinesScreen:
		hints = []string{hint("Up/Down", "Scroll"), hint("PgUp/PgDn", "Page"),
			hint("Home/End", "Jump"), hint("g/Esc", "Back to annotation")}
	case resolutionScreen:
		move := hint("Up/Dn", "Move") + "  " + hint("Space", "Select")
		if m.controls.reading {
			move = hint("Up/Dn", "Scroll") + " " + hint("Home/End", "Jump")
		}
		return []string{move + "  " + hint("Tab", "Pane"),
			hint("PgUp/Dn", "Text") + "  " + hint("Enter", "Save") + "  " + quit}
	case resolutionExplanationScreen:
		hints = []string{hint("Up/Down", "Scroll"), hint("PgUp/PgDn", "Page"),
			hint("Home/End", "Jump"), hint("e/Esc", "Back to review")}
	case doneScreen, resolutionDoneScreen:
		if scrollCompletion {
			hints = []string{hint("Up/Down", "Scroll"), hint("PgUp/PgDn", "Page"), hint("Home/End", "Jump")}
		}
	}
	if m.screen != nameScreen {
		hints = append(hints, quit)
	}
	return hintRows(width, hints...)
}

func (m *app) noticeLines() []string {
	text := &m.notice.text
	if m.screen == exampleScreen || m.screen == guidelinesScreen ||
		m.screen == resolutionExplanationScreen || text.content == "" {
		return nil
	}
	maxRows := min(4, max(2, m.height/8))
	width := m.width
	wrapped := ansi.Wrap(text.content, width, "")
	overflow := strings.Count(wrapped, "\n")+1 > maxRows
	if overflow {
		width -= 14
	}
	text.size(width, maxRows)
	lines := text.visible()
	style := failure
	if m.notice.warning {
		style = warning
	}
	for i, line := range lines {
		lines[i] = style.Render(line)
		if overflow {
			lines[i] = pad(lines[i], width) + " "
			if i == 0 {
				lines[i] += hint("Alt+Up/Down", "")
			} else {
				if text.top > 0 {
					lines[i] += m.glyphs.up
				}
				if text.top < text.lastTop() {
					lines[i] += m.glyphs.down
				}
			}
		}
	}
	if m.screen == liveScreen && !overflow && !m.notice.warning && m.height >= 20 {
		lines = append(lines, muted.Render("Selection retained. Enter retries."))
	}
	return lines
}

func (m *app) document(doc *scrollArea, width, height int) []string {
	contentWidth := min(88, width-4)
	doc.size(contentWidth-2, height)
	lines := doc.view(height, m.glyphs)
	for i, line := range lines {
		lines[i] = strings.Repeat(" ", (width-contentWidth)/2) + line
	}
	return lines
}

func (m *app) entryHeading(heading string) string {
	rule := muted.Render(strings.Repeat(m.glyphs.horizontal, 2))
	return rule + " " + bold.Render(heading) + " " + rule
}

func (m *app) feedbackEntry(heading string, item trainingItem, answer *labels) string {
	labelLines := bold.Render("Gold labels:") + " " + item.gold.description()
	if answer != nil {
		labelLines = bold.Render("Your answer:") + " " + answer.description() + "\n" + labelLines
	}
	return fmt.Sprintf("%s\n\n%s\n\n%s\n\n%s\n%s",
		m.entryHeading(heading), displayText(item.text), labelLines,
		bold.Render("Explanation"), displayText(item.explanation))
}

func (m *app) examplesDocument() string {
	entries := make([]string, 0, len(m.pack.examples))
	for i, item := range m.pack.examples {
		entries = append(entries, m.feedbackEntry(fmt.Sprintf("Example %02d", i+1), item, nil))
	}
	return strings.Join(entries, "\n\n")
}

func (m *app) reviewDocument() string {
	if !m.reviewAll && m.retry.complete() {
		return "No missed items in this round."
	}
	title := "MISSED ITEMS"
	if m.reviewAll {
		title = "ALL ITEMS"
	}
	entries := []string{muted.Render(title)}
	for _, feedback := range m.feedback {
		heading := fmt.Sprintf("Item %02d", feedback.position)
		if feedback.answer != feedback.item.gold {
			entries = append(entries, m.feedbackEntry(heading+" - To retry", feedback.item, &feedback.answer))
		} else if m.reviewAll {
			entries = append(entries, m.feedbackEntry(heading+" - Correct", feedback.item, nil))
		}
	}
	return strings.Join(entries, "\n\n")
}

func practiceItemCount(n int) string {
	if n == 1 {
		return "1 item"
	}
	return fmt.Sprintf("%d items", n)
}

func (m *app) nameView(width, height int) ([]string, *tea.Cursor) {
	fieldWidth := min(44, width-4)
	m.nameInput.SetWidth(fieldWidth - 5)
	lines := []string{center(bold.Render("Track A annotator"), width)}
	if height >= 10 {
		lines = append(lines, center(muted.Render("Emotion annotation workspace"), width), "")
	}
	lines = append(lines, center(bold.Render("Annotator name"), width))
	fieldRow := len(lines) + 1
	for _, line := range m.glyphs.panel("", fieldWidth, 3, true, []string{m.nameInput.View()}) {
		lines = append(lines, center(line, width))
	}
	lines = append(lines, center(muted.Render("Your name is saved locally."), width),
		center(actionStyle.Render(hint("Enter", "Continue")), width))
	cursor := m.nameInput.Cursor()
	if cursor != nil {
		cursor.Position.X += (width-fieldWidth)/2 + 2
		cursor.Position.Y += max(0, (height-len(lines))/2) + fieldRow
	}
	return centerBlock(lines, height), cursor
}

func (m *app) transition(width, height int) []string {
	lines := []string{success.Render("[Complete]"), "", bold.Render("Practice complete"), ""}
	if m.screen == readyScreen {
		lines = append(lines, strings.Split(ansi.Wrap("You are ready to start or resume live annotation.", width-4, ""), "\n")...)
		lines = append(lines, "", actionStyle.Render(hint("Enter", "Continue")))
	} else {
		lines = append(lines, "All practice items are complete.", "Your progress is saved.")
	}
	for i, line := range lines {
		lines[i] = center(line, width)
	}
	return centerBlock(lines, height)
}

func (m *app) completionDocument() string {
	if m.screen == resolutionDoneScreen {
		total := len(m.resolution.items)
		message := fmt.Sprintf("%d items saved, %d reviewed.", total, len(m.resolution.queue))
		return savedOutputDocument("Resolution complete", total, total, message, m.resolution.path)
	}
	count := len(m.live.rows)
	message := fmt.Sprintf("All %d summaries are saved.", count)
	return savedOutputDocument("Annotation complete", count, len(m.live.order), message, m.live.path)
}

func savedOutputDocument(title string, count, total int, message, path string) string {
	if strings.ContainsFunc(path, unicode.IsControl) {
		path = strconv.QuoteToGraphic(path)
	}
	return fmt.Sprintf("%s\n\n%s\n\n%d / %d\n%s\n\n%s\n%s", success.Render("[Saved]"),
		bold.Render(title), count, total, message, muted.Render("OUTPUT FILE"), path)
}
