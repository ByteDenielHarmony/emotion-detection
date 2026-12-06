package main

import (
	"fmt"
	"math/bits"
	"strings"
)

const (
	noEmotionControl = len(emotions)
	reviewControl    = noEmotionControl + 1
)

type annotationControls struct {
	answer       labels
	explicitNone bool
	needsReview  bool
	focused      int
	reading      bool
}

func (c annotationControls) valid() bool { return c.answer != 0 || c.explicitNone }

func (c *annotationControls) toggle() {
	switch c.focused {
	case noEmotionControl:
		c.explicitNone = !c.explicitNone
		c.answer = 0
	case reviewControl:
		c.needsReview = !c.needsReview
	default:
		c.answer ^= 1 << c.focused
		c.explicitNone = false
	}
}

func (c annotationControls) status() string {
	switch n := bits.OnesCount(uint(c.answer)); {
	case c.explicitNone:
		return "No target emotion selected"
	case n == 0:
		return "Answer required"
	case n == 1:
		return "1 emotion selected"
	default:
		return fmt.Sprintf("%d emotions selected", n)
	}
}

func controlRows(columns int, live bool) [][]int {
	var rows [][]int
	for i := 0; i < len(emotions); i += columns {
		var row []int
		for j := i; j < min(i+columns, len(emotions)); j++ {
			row = append(row, j)
		}
		rows = append(rows, row)
	}
	rows = append(rows, []int{noEmotionControl})
	if live {
		rows = append(rows, []int{reviewControl})
	}
	return rows
}

func (c *annotationControls) move(key string, rows [][]int) {
	for y, row := range rows {
		for x, index := range row {
			if index != c.focused {
				continue
			}
			switch key {
			case "home":
				c.focused = rows[0][0]
			case "end":
				c.focused = rows[len(rows)-1][0]
			case "up":
				target := rows[max(0, y-1)]
				c.focused = target[min(x, len(target)-1)]
			case "down":
				target := rows[min(y+1, len(rows)-1)]
				c.focused = target[min(x, len(target)-1)]
			case "left":
				c.focused = row[max(0, x-1)]
			case "right":
				c.focused = row[min(x+1, len(row)-1)]
			}
			return
		}
	}
}

func (c annotationControls) checkbox(index int) string {
	var name string
	var selected bool
	switch index {
	case noEmotionControl:
		name, selected = "No target emotion", c.explicitNone
	case reviewControl:
		name, selected = "Needs review", c.needsReview
	default:
		name, selected = emotionName(index), c.answer.has(index)
	}
	marker := " "
	if selected {
		marker = "x"
	}
	label := "[" + marker + "] " + name
	if !c.reading && c.focused == index {
		return "> " + focused.Render(label)
	}
	return "  " + label
}

func (m *app) annotationKey(key string) {
	switch key {
	case "tab", "shift+tab":
		m.controls.reading = !m.controls.reading
	case "t":
		m.toggleTranslation()
	case "pgup", "pgdown":
		m.body.scroll(key)
	case "home", "end", "up", "down":
		if m.controls.reading {
			m.body.scroll(key)
		} else {
			m.controls.move(key, controlRows(m.controlColumns, m.screen == liveScreen))
		}
	case "left", "right":
		if !m.controls.reading {
			m.controls.move(key, controlRows(m.controlColumns, m.screen == liveScreen))
		}
	case "space":
		if !m.controls.reading {
			m.controls.toggle()
			if m.controls.valid() && m.notice.warning {
				m.clearNotice()
			}
		}
	}
}

func (m *app) toggleTranslation() {
	if m.alternate.content != "" {
		m.body, m.alternate = m.alternate, m.body
		m.translated = !m.translated
	}
}

func (m *app) sampleTitle(title string) string {
	switch {
	case m.translated:
		return "Translation (t Original, c Copy)"
	case m.alternate.content != "":
		return "Original (t Translation, c Copy)"
	default:
		return title + " (c Copy)"
	}
}

func (m *app) workspace(width, height int) []string {
	const controlsTitle = "Annotation (g Guidelines)"
	live := m.screen == liveScreen
	title := "Practice text"
	if live {
		title = "Summary"
	}
	title = m.sampleTitle(title)
	if width >= 100 && height >= 8 {
		m.controlColumns = 1
		left := (width - 1) * 2 / 3
		right := width - left - 1
		if height >= 14 {
			text := m.readingPane(left-4, height-2)
			controls := append(m.controlLines(right-4, true), "", muted.Render(m.controls.status()))
			if guide := m.guidelinesPreview(min(92, right-4), height-2-len(controls)-2); len(guide) > 0 {
				controls = append(controls, "", m.glyphs.paneTitle(m.guidelinesHeading(), right-4, false))
				controls = append(controls, guide...)
			}
			return joinPanes(
				m.glyphs.panel(title, left, height, m.controls.reading, text),
				m.glyphs.panel(controlsTitle, right, height, !m.controls.reading, controls),
				left,
			)
		}
		text := append([]string{m.glyphs.paneTitle(title, left, m.controls.reading)},
			m.readingPane(left, height-1)...)
		controls := append([]string{m.glyphs.paneTitle(controlsTitle, right, !m.controls.reading)},
			m.controlLines(right, false)...)
		if len(controls) < height {
			controls = append(controls, muted.Render(m.controls.status()))
		}
		return joinPanes(text, fillLines(controls, height), left)
	}

	m.controlColumns = 2
	if width >= 60 {
		m.controlColumns = 3
	}
	if width >= 60 && height >= 15 {
		controls := append(m.controlLines(width-4, true), muted.Render(m.controls.status()))
		controlsHeight := len(controls) + 2
		textHeight := height - controlsHeight
		return append(
			m.stackedReading(title, width, textHeight, true),
			m.glyphs.panel(controlsTitle, width, controlsHeight, !m.controls.reading, controls)...,
		)
	}

	controls := append([]string{m.glyphs.paneTitle(controlsTitle, width, !m.controls.reading)},
		m.controlLines(width, false)...)
	if height-len(controls) >= 6 {
		controls = append(controls, muted.Render(m.controls.status()))
	}
	return append(m.stackedReading(title, width, height-len(controls), false), controls...)
}

func (m *app) stackedReading(title string, width, height int, bordered bool) []string {
	frameRows, contentWidth := 1, width
	if bordered {
		frameRows, contentWidth = 2, width-4
	}
	readingRows := max(1, height-frameRows)
	m.body.wrapTo(min(92, contentWidth-2))
	// Only use rows left after the entire source text fits in the reading pane.
	guide := m.guidelinesPreview(min(92, contentWidth), readingRows-len(m.body.lines)-frameRows)
	if len(guide) > 0 {
		readingRows -= len(guide) + frameRows
	}
	text := m.readingPane(contentWidth, readingRows)
	if bordered {
		lines := m.glyphs.panel(title, width, readingRows+frameRows, m.controls.reading, text)
		if len(guide) > 0 {
			lines = append(lines, m.glyphs.panel(m.guidelinesHeading(), width, len(guide)+frameRows, false, guide)...)
		}
		return lines
	}
	lines := append([]string{m.glyphs.paneTitle(title, width, m.controls.reading)}, text...)
	if len(guide) > 0 {
		lines = append(lines, m.glyphs.paneTitle(m.guidelinesHeading(), width, false))
		lines = append(lines, guide...)
	}
	return lines
}

func (m *app) readingPane(width, height int) []string {
	m.body.size(min(92, width-2), height)
	return m.body.view(height, m.glyphs)
}

func (m *app) controlLines(width int, detailed bool) []string {
	var lines []string
	if detailed {
		lines = append(lines, muted.Render("EMOTIONS"))
	}
	for _, row := range controlRows(m.controlColumns, m.screen == liveScreen) {
		if row[0] >= noEmotionControl {
			if detailed {
				lines = append(lines, m.glyphs.rule(width))
			}
			lines = append(lines, m.controls.checkbox(row[0]))
			continue
		}
		var line strings.Builder
		for i, index := range row {
			control := m.controls.checkbox(index)
			if i < len(row)-1 {
				control = pad(control, width/m.controlColumns)
			}
			line.WriteString(control)
		}
		lines = append(lines, line.String())
	}
	return lines
}

func joinPanes(left, right []string, leftWidth int) []string {
	lines := make([]string, len(left))
	for i, line := range left {
		lines[i] = pad(line, leftWidth) + " " + right[i]
	}
	return lines
}
