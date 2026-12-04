package main

import (
	"strings"

	"github.com/charmbracelet/x/ansi"
)

type wrappedLine struct {
	text   string
	line   int // original line
	column int // approximate display-cell offset within the original line
}

// scrollArea keeps the reading position local to a document or notice.
type scrollArea struct {
	content      string
	wrapPath     bool
	centerBefore int
	lines        []wrappedLine
	width        int
	height       int
	top          int
}

func (s *scrollArea) setContent(content string) {
	*s = scrollArea{content: content}
}

func (s *scrollArea) size(width, height int) {
	s.wrapTo(width)
	s.height = max(1, height)
	s.top = min(s.top, s.lastTop())
}

func (s *scrollArea) wrapTo(width int) {
	width = max(1, width)
	if s.width != width || s.lines == nil {
		s.rewrap(width)
	}
}

func (s *scrollArea) rewrap(width int) {
	var anchor wrappedLine
	if len(s.lines) > 0 {
		anchor = s.lines[s.top]
	}
	s.width = width
	s.lines = s.lines[:0]
	s.top = 0
	original := strings.Split(s.content, "\n")
	for i, line := range original {
		wrapped := ansi.Wrap(line, width, "")
		if s.wrapPath && i == len(original)-1 {
			wrapped = wrapFilePath(line, width)
		}
		column := 0
		for _, part := range strings.Split(wrapped, "\n") {
			if i == anchor.line && column <= anchor.column {
				s.top = len(s.lines)
			}
			s.lines = append(s.lines, wrappedLine{text: part, line: i, column: column})
			column += ansi.StringWidth(part)
		}
	}
}

// Prefer directory boundaries, but preserve every character in long path components.
func wrapFilePath(path string, width int) string {
	var lines []string
	for ansi.StringWidth(path) > width {
		part := ansi.Truncate(path, width, "")
		if separator := strings.LastIndexAny(part, `/\`); separator > 0 {
			part = part[:separator+1]
		}
		lines = append(lines, part)
		path = path[len(part):]
	}
	return strings.Join(append(lines, path), "\n")
}

func (s scrollArea) lastTop() int { return max(0, len(s.lines)-s.height) }

func (s *scrollArea) scroll(key string) {
	switch key {
	case "up":
		s.top--
	case "down":
		s.top++
	case "pgup":
		s.top -= s.height
	case "pgdown":
		s.top += s.height
	case "home":
		s.top = 0
	case "end":
		s.top = s.lastTop()
	}
	s.top = min(max(0, s.top), s.lastTop())
}

func (s scrollArea) visible() []string {
	var lines []string
	for _, line := range s.lines[s.top:min(s.top+s.height, len(s.lines))] {
		lines = append(lines, line.text)
	}
	return lines
}

func (s scrollArea) view(height int, glyphs uiGlyphs) []string {
	lines := s.visible()
	for i, line := range lines {
		if s.lines[s.top+i].line < s.centerBefore {
			lines[i] = center(line, s.width+2)
		}
	}
	if s.lastTop() > 0 {
		thumb := s.top * (s.height - 1) / s.lastTop()
		for i, line := range lines {
			mark := glyphs.track
			switch {
			case s.height == 1 && s.top > 0 && s.top < s.lastTop():
				mark = glyphs.both
			case i == 0 && s.top > 0:
				mark = glyphs.up
			case i == s.height-1 && s.top < s.lastTop():
				mark = glyphs.down
			case i == thumb:
				mark = glyphs.thumb
			}
			lines[i] = pad(line, s.width) + " " + muted.Render(mark)
		}
	}
	return fillLines(lines, height)
}
