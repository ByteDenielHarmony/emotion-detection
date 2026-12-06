package main

import (
	"errors"
	"path/filepath"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"
)

func TestWorkspaceKeyboardAndResize(t *testing.T) {
	dir := t.TempDir()
	pack := testPack(t, dir)
	id := pack.practiceIDs[0]
	item := pack.practice[id]
	item.text = strings.Repeat("Résumé — 你好 👩🏽‍💻\n", 70)
	pack.practice[id] = item
	m, err := newApp(dir, pack, nil)
	if err != nil {
		t.Fatal(err)
	}
	m.Update(tea.KeyPressMsg{Code: 'q', Text: "q"})
	if m.nameInput.Value() != "q" {
		t.Fatal("q did not behave as ordinary name input")
	}
	press(m, tea.KeyEnter)
	resize(m, 120, 27)
	press(m, tea.KeyDown, tea.KeyDown, tea.KeyDown, ' ')
	if m.controls.focused != 3 || m.controls.answer != 1<<3 {
		t.Fatal("wide controls did not move to and toggle Sadness")
	}
	press(m, tea.KeyPgDown, tea.KeyTab, ' ')
	before, top := m.controls, m.body.top
	if !before.reading || before.answer != 1<<3 || top == 0 {
		t.Fatal("paging or switching panes changed the answer")
	}
	press(m, 'g', tea.KeyEnd, tea.KeyEnter)
	if m.screen != guidelinesScreen ||
		!strings.Contains(ansi.Strip(m.View().Content), "Mark Needs review if a second reasonable reading") {
		t.Fatal("could not read the end of the guide")
	}
	press(m, 'g')
	if m.screen != practiceScreen || len(m.practice.Answers) != 0 || m.body.top != top || m.controls != before {
		t.Fatal("consulting the guide changed the draft or reading position")
	}
	press(m, 'e', tea.KeyEnd)
	examplesTop := m.examples.top
	if examplesTop == 0 || !strings.Contains(m.examples.content, "Example 15") {
		t.Fatal("reference document does not contain all 15 examples")
	}
	press(m, tea.KeyLeft, tea.KeyRight)
	if m.examples.top != examplesTop {
		t.Fatal("left/right changed the examples document position")
	}
	press(m, tea.KeyEscape)
	if m.body.top != top || m.controls != before {
		t.Fatal("closing examples did not restore the reading position and draft")
	}
	press(m, 'e')
	if m.examples.top != examplesTop {
		t.Fatal("reopening examples did not return to the last position")
	}
	press(m, 'e')

	resize(m, 26, 10)
	press(m, tea.KeyDown, ' ', tea.KeyEnter)
	resize(m, 36, 14)
	if m.screen != practiceScreen || m.controls != before || m.body.top != top {
		t.Fatal("resize or unsupported terminal input changed the draft")
	}
	m.Update(tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift})
	press(m, tea.KeyLeft)
	if m.controls.reading || m.controls.focused != 2 || m.controls.answer != 1<<3 {
		t.Fatal("the compact grid did not move left without changing the answer")
	}
	press(m, ' ')
	if m.controls.answer != 1<<2|1<<3 {
		t.Fatal("expected multiple emotions to remain selected")
	}
	press(m, tea.KeyEnd, ' ')
	if !m.controls.explicitNone || m.controls.answer != 0 {
		t.Fatal("selecting No target emotion did not clear emotions")
	}
	press(m, ' ', tea.KeyEnter)
	if m.controls.valid() || !m.notice.warning {
		t.Fatal("deselecting No target emotion did not require a new answer")
	}
	press(m, tea.KeyHome, ' ')
	if m.notice.text.content != "" {
		t.Fatal("a valid answer did not clear the validation warning")
	}
	press(m, '5', 'r')
	if m.controls.answer != 1 || m.controls.needsReview {
		t.Fatal("removed numeric or review shortcut changed the answer")
	}
	press(m, tea.KeyTab, tea.KeyEnter)
	if len(m.practice.Answers) != 1 || m.controls != (annotationControls{reading: true}) || m.body.top != 0 {
		t.Fatal("submitting from the reading pane did not advance while keeping focus")
	}
}

func TestGuidelinesUseSpareAnnotationSpace(t *testing.T) {
	const englishRule = "Whose emotion is it"
	const russianRule = "Чья это эмоция"
	dir := t.TempDir()
	m, err := newApp(dir, testPack(t, dir), nil)
	if err != nil {
		t.Fatal(err)
	}
	m.live = &liveSession{order: []sample{
		{id: "1", text: "A short source text.", translation: "Короткий перевод."},
	}}
	m.show(liveScreen)
	for _, width := range []int{80, 120} {
		resize(m, width, 28)
		assertFrameSize(t, m)
		frame := ansi.Strip(m.View().Content)
		if !strings.Contains(frame, englishRule) || !strings.Contains(frame, "A short source text.") {
			t.Fatalf("the %d-column annotation view did not show the guide alongside the source", width)
		}
		press(m, 't')
		assertFrameSize(t, m)
		frame = ansi.Strip(m.View().Content)
		if !strings.Contains(frame, russianRule) || !strings.Contains(frame, "Короткий перевод.") ||
			strings.Contains(frame, englishRule) {
			t.Fatalf("the %d-column annotation view did not switch the inline guide to Russian", width)
		}
		press(m, 't')
	}
	resize(m, 36, 14)
	frame := ansi.Strip(m.View().Content)
	if strings.Contains(frame, englishRule) || !strings.Contains(frame, "g Guidelines") ||
		!strings.Contains(frame, "A short source text.") {
		t.Fatal("the compact view did not prioritize the source and advertise the guide")
	}
	toggleControl(m, reviewControl)
	press(m, 'g')
	assertFrameSize(t, m)
	if m.screen != guidelinesScreen || !strings.Contains(ansi.Strip(m.View().Content), englishRule) {
		t.Fatal("the full guide was inaccessible from compact live annotation")
	}
	press(m, tea.KeyEnd)
	englishTop := m.currentGuidelines().top
	press(m, tea.KeyEscape, 't', 'g')
	assertFrameSize(t, m)
	frame = ansi.Strip(m.View().Content)
	if m.screen != guidelinesScreen || !strings.Contains(frame, russianRule) ||
		strings.Contains(frame, englishRule) || m.currentGuidelines().top != 0 {
		t.Fatal("the full Russian guide did not open at the beginning")
	}
	press(m, tea.KeyEnd)
	russianTop := m.currentGuidelines().top
	press(m, tea.KeyEscape, 't', 'g')
	if englishTop == 0 || m.currentGuidelines().top != englishTop {
		t.Fatal("switching languages lost the English guide position")
	}
	press(m, tea.KeyEscape, 't', 'g')
	if russianTop == 0 || m.currentGuidelines().top != russianTop {
		t.Fatal("switching languages lost the Russian guide position")
	}
	press(m, tea.KeyEscape)
	if m.screen != liveScreen || !m.translated || !m.controls.needsReview || m.controls.focused != reviewControl {
		t.Fatal("returning from the guide discarded the live draft")
	}
}

func TestTranslationAndCopyUseTheDisplayedText(t *testing.T) {
	dir := t.TempDir()
	m, err := newApp(dir, testPack(t, dir), nil)
	if err != nil {
		t.Fatal(err)
	}
	original := "First English line\n" + strings.Repeat("More English text.\n", 20)
	translation := "Primera línea en español\n" + strings.Repeat("Más texto en español.\n", 20)
	m.live = &liveSession{
		path: filepath.Join(dir, "annotations.csv"),
		order: []sample{
			{id: "1", text: original, translation: translation},
			{id: "2", text: "Untranslated summary"},
		},
	}
	var copies []string
	m.writeClipboard = func(text string) error {
		copies = append(copies, text)
		return nil
	}
	m.show(liveScreen)
	resize(m, 36, 14)
	toggleControl(m, 0)
	press(m, tea.KeyPgDown, tea.KeyTab, 'c')
	top, draft := m.body.top, m.controls
	press(m, 't', 'c')
	frame := ansi.Strip(m.View().Content)
	if m.body.top != 0 || !strings.Contains(frame, "Translation (t Original, c Copy)") ||
		!strings.Contains(frame, "Primera línea en español") || strings.Contains(frame, "English") {
		t.Fatal("translation did not replace the original in the reading pane")
	}
	assertFrameSize(t, m)
	if len(copies) != 2 || copies[0] != original || copies[1] != translation {
		t.Fatal("copy did not use the full text of the currently displayed version")
	}
	press(m, 't')
	if m.body.top != top || m.controls != draft || m.body.content != original {
		t.Fatal("returning to the original changed the draft or reading position")
	}
	press(m, 't', tea.KeyEnter, 't')
	if len(m.live.rows) != 1 || m.translated || m.body.content != "Untranslated summary" ||
		strings.Contains(ansi.Strip(m.View().Content), "t Translation") {
		t.Fatal("the translation toggle did not reset or hide for the next untranslated item")
	}
	m.writeClipboard = func(string) error { return errors.New("no native clipboard") }
	_, cmd := m.Update(tea.KeyPressMsg{Code: 'c'})
	if cmd == nil || cmd() != tea.SetClipboard("Untranslated summary")() {
		t.Fatal("native clipboard failure did not fall back to the terminal clipboard")
	}
}

func TestScreensFitSupportedTerminalSizes(t *testing.T) {
	t.Setenv("LC_ALL", "C")
	dir := t.TempDir()
	pack := testPack(t, dir)
	m, err := newApp(dir, pack, nil)
	if err != nil {
		t.Fatal(err)
	}
	m.live = &liveSession{order: []sample{
		{id: "invisible-source-id", text: strings.Repeat("Wide words and emoji 👩🏽‍💻 日本語. ", 25)},
	}}
	m.live.path = "/output/" + strings.Repeat("long directory/", 22) + "result.csv"
	m.practice.Answers = make([]labels, len(pack.practiceIDs))

	for _, current := range []screen{nameScreen, practiceDoneScreen, readyScreen, reviewScreen, exampleScreen, guidelinesScreen, liveScreen, doneScreen, practiceScreen} {
		if current == practiceScreen {
			m.practice.Answers = nil
		}
		if current == doneScreen {
			m.live.rows = [][]string{{"invisible-source-id"}}
		}
		m.show(current)
		if current == liveScreen || current == nameScreen || current == practiceScreen {
			m.setNotice("Could not save your answer: "+strings.Repeat("long detail ", 30), false)
		}
		for _, width := range []int{36, 37, 59, 60, 80, 99, 100, 120, 180} {
			for _, height := range []int{14, 15, 16, 17, 18, 22, 32} {
				resize(m, width, height)
				assertFrameSize(t, m)
				if current == reviewScreen {
					press(m, 'f')
					assertFrameSize(t, m)
					press(m, 'f')
				}
				if current == practiceScreen || current == liveScreen {
					frame := ansi.Strip(m.View().Content)
					for _, label := range []string{"Anger", "Fear", "Joy", "Sadness", "Surprise", "No target emotion", "Enter"} {
						if !strings.Contains(frame, label) {
							t.Fatalf("screen %v at %dx%d clipped %q", current, width, height, label)
						}
					}
					if m.body.height < 1 || strings.Contains(frame, "invisible-source-id") ||
						strings.Contains(frame, "Needs review") != (current == liveScreen) {
						t.Fatalf("screen %v at %dx%d did not preserve the reading and controls", current, width, height)
					}
					press(m, tea.KeyTab)
					assertFrameSize(t, m)
					press(m, tea.KeyTab)
				}
			}
		}
	}
	resize(m, 2, 1)
	assertFrameSize(t, m)
	resize(m, 0, 0)
	if m.View().Content != "" {
		t.Fatal("a zero-size terminal should render an empty view")
	}
}

func TestAllMissedReviewAndCompletionPathScroll(t *testing.T) {
	dir := t.TempDir()
	pack := testPack(t, dir)
	m, err := newApp(dir, pack, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, id := range pack.practiceIDs {
		m.practice.Answers = append(m.practice.Answers, pack.practice[id].gold^1)
	}
	m.showPractice()
	resize(m, 36, 14)
	screenText := ansi.Strip(m.View().Content)
	for _, part := range []string{"Correct: 0", "To retry: 35", "Round accuracy: 0%", "MISSED ITEMS"} {
		if !strings.Contains(screenText, part) {
			t.Fatalf("all-missed review lacks %q:\n%s", part, screenText)
		}
	}
	for range 2 {
		details := ansi.Strip(m.body.content)
		if !strings.Contains(details, "Practice text 35") ||
			!strings.Contains(details, "Your answer: No target emotion\nGold labels: Anger") ||
			!strings.Contains(details, "Your answer: Anger\nGold labels: No target emotion") {
			t.Fatal("all-missed round did not distinguish an explicit none from the correct answer")
		}
		press(m, 'f')
	}
	m.live = &liveSession{
		path:  "/annotation/" + strings.Repeat("my directory/", 30) + "the-final-file.csv",
		order: []sample{{id: "1", text: "Done"}},
		rows:  [][]string{{"1"}},
	}
	m.show(doneScreen)
	resize(m, 36, 14)
	press(m, tea.KeyEnd)
	if m.body.top != m.body.lastTop() || !strings.Contains(ansi.Strip(m.View().Content), "csv") {
		t.Fatal("long output path did not scroll to its end")
	}
	var pathLines []string
	for _, line := range m.body.lines {
		if line.line == 8 {
			pathLines = append(pathLines, line.text)
		}
	}
	if strings.Join(pathLines, "") != m.live.path {
		t.Fatal("wrapping lost characters from the path")
	}
}

func resize(m *app, width, height int) {
	m.Update(tea.WindowSizeMsg{Width: width, Height: height})
}

func assertFrameSize(t *testing.T, m *app) {
	t.Helper()
	lines := strings.Split(m.View().Content, "\n")
	if len(lines) > m.height {
		t.Fatalf("screen %v at %dx%d rendered %d rows", m.screen, m.width, m.height, len(lines))
	}
	for _, line := range lines {
		if width := ansi.StringWidth(line); width > m.width {
			t.Fatalf("screen %v at %dx%d rendered %d columns: %q",
				m.screen, m.width, m.height, width, ansi.Strip(line))
		}
	}
}
