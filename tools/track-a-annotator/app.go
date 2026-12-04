package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
)

type screen int

const (
	nameScreen screen = iota
	practiceScreen
	reviewScreen
	exampleScreen
	practiceDoneScreen
	readyScreen
	liveScreen
	doneScreen
)

type liveBatch struct {
	name  string
	input subset
}

type app struct {
	stateDir     string
	practicePath string
	batch        *liveBatch
	pack         trainingPack
	profile      profile
	practice     practiceState
	live         *liveSession
	liveStart    time.Time
	liveEnd      time.Time
	startingRows int

	screen        screen
	exampleReturn screen
	example       int
	answer        labels
	explicitNone  bool
	needsReview   bool
	notice        string
	nameInput     textinput.Model
	body          viewport.Model
	width, height int
}

func newApp(stateDir string, pack trainingPack, batch *liveBatch) (*app, error) {
	m := &app{
		stateDir:     stateDir,
		practicePath: filepath.Join(stateDir, "practice-"+pack.digest+".json"),
		batch:        batch,
		pack:         pack,
		width:        80,
		height:       24,
		nameInput:    textinput.New(),
		body:         viewport.New(),
	}
	m.nameInput.CharLimit = 64
	m.body.SoftWrap = true
	m.body.FillHeight = true
	found, err := readJSON(filepath.Join(stateDir, "profile.json"), &m.profile)
	if err != nil {
		return nil, err
	}
	if found && !validName(m.profile.Name) {
		return nil, fmt.Errorf("invalid annotator name in %s", filepath.Join(stateDir, "profile.json"))
	}
	m.practice, err = loadPractice(m.practicePath, m.pack)
	if err != nil {
		return nil, err
	}
	m.showPractice()
	if !found {
		m.show(nameScreen)
	}
	m.layout()
	return m, nil
}

func (m *app) Init() tea.Cmd {
	if m.screen == nameScreen {
		return m.nameInput.Focus()
	}
	return nil
}

func (m *app) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	defer m.layout()
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil
	case tea.KeyPressMsg:
		key := msg.String()
		if key == "ctrl+c" || (key == "q" && m.screen != nameScreen) {
			return m, tea.Quit
		}
		if m.tooSmall() || m.handleKey(key) {
			return m, nil
		}
	}
	var cmd tea.Cmd
	if m.screen == nameScreen {
		m.nameInput, cmd = m.nameInput.Update(msg)
	} else {
		m.body, cmd = m.body.Update(msg)
	}
	return m, cmd
}

func (m *app) handleKey(key string) bool {
	if m.screen == exampleScreen {
		switch key {
		case "e", "esc":
			m.show(m.exampleReturn)
		case "left":
			m.example = max(0, m.example-1)
			m.show(exampleScreen)
		case "right":
			m.example = min(len(m.pack.examples)-1, m.example+1)
			m.show(exampleScreen)
		default:
			return false
		}
		return true
	}
	if key == "enter" {
		m.confirm()
		return true
	}
	if key == "e" && (m.screen == practiceScreen || m.screen == reviewScreen) {
		m.exampleReturn = m.screen
		m.show(exampleScreen)
		return true
	}
	if m.screen != practiceScreen && m.screen != liveScreen {
		return false
	}
	switch key {
	case "1", "2", "3", "4", "5":
		m.answer ^= 1 << (key[0] - '1')
		m.explicitNone = false
		m.notice = ""
	case "0":
		m.answer = 0
		m.explicitNone = true
		m.notice = ""
	case "r":
		if m.screen != liveScreen {
			return false
		}
		m.needsReview = !m.needsReview
	default:
		return false
	}
	return true
}

func (m *app) confirm() {
	switch m.screen {
	case nameScreen:
		name := strings.TrimSpace(m.nameInput.Value())
		if !validName(name) {
			m.notice = "Enter a name to continue."
			return
		}
		next := profile{Name: name}
		if err := writeJSON(filepath.Join(m.stateDir, "profile.json"), next); err != nil {
			m.notice = fmt.Sprintf("Could not save your name: %v", err)
			return
		}
		m.profile = next
		m.nameInput.Blur()
		m.showPractice()
	case readyScreen:
		session, err := loadLive(m.stateDir, m.batch.name, m.profile.Name, m.batch.input)
		if err != nil {
			m.notice = fmt.Sprintf("Could not open live annotation: %v", err)
			return
		}
		m.live = session
		if session.complete() {
			m.show(doneScreen)
			return
		}
		m.liveStart = time.Now()
		m.startingRows = len(session.rows)
		m.show(liveScreen)
	case reviewScreen:
		_, next := m.practice.review(m.pack)
		m.savePractice(next)
	case practiceScreen, liveScreen:
		if m.answer == 0 && !m.explicitNone {
			m.notice = "Select one or more emotions, or press 0 for no target emotion."
			return
		}
		m.submitAnswer()
	}
}

func (m *app) savePractice(next practiceState) {
	if err := writeJSON(m.practicePath, next); err != nil {
		m.notice = fmt.Sprintf("Could not save practice progress: %v", err)
		return
	}
	m.practice = next
	m.resetAnswer()
	m.showPractice()
}

func (m *app) submitAnswer() {
	if m.screen == practiceScreen {
		next := m.practice
		next.Answers = append(next.Answers, m.answer)
		m.savePractice(next)
		return
	}
	if err := m.live.submit(m.answer, m.needsReview); err != nil {
		m.notice = fmt.Sprintf("Could not save your answer: %v", err)
		return
	}
	m.resetAnswer()
	if m.live.complete() {
		m.liveEnd = time.Now()
		m.show(doneScreen)
	} else {
		m.show(liveScreen)
	}
}

func (m *app) resetAnswer() {
	m.answer, m.explicitNone, m.needsReview = 0, false, false
}

func (m *app) showPractice() {
	switch {
	case m.practice.complete() && m.batch == nil:
		m.show(practiceDoneScreen)
	case m.practice.complete():
		m.show(readyScreen)
	case m.practice.roundFinished():
		m.show(reviewScreen)
	default:
		m.show(practiceScreen)
	}
}

func (m *app) show(next screen) {
	m.screen = next
	m.notice = ""
	var content string
	switch next {
	case nameScreen:
		content = "Enter your name. It is saved locally."
	case practiceScreen:
		id := m.practice.Pending[len(m.practice.Answers)]
		content = m.pack.practice[id].text
	case reviewScreen:
		correct, retry := m.practice.review(m.pack)
		var review strings.Builder
		fmt.Fprintf(&review, "%d correct this round. %d to retry.", len(correct), len(retry.Pending))
		if len(retry.Pending) == 0 {
			review.WriteString("\nAll practice items are complete.")
		}
		for _, item := range correct {
			review.WriteString("\n\n" + workedExample(item))
		}
		content = review.String()
	case exampleScreen:
		content = workedExample(m.pack.examples[m.example])
	case practiceDoneScreen:
		content = "All practice items are complete. Your progress is saved."
	case readyScreen:
		content = "Practice complete. Press Enter when you're ready to start or resume live annotation."
	case liveScreen:
		content = m.live.order[len(m.live.rows)].text
	case doneScreen:
		content = fmt.Sprintf("All %d summaries are saved.\n\n%s", len(m.live.rows), m.live.path)
	}
	m.body.SetContent(displayText(content))
	m.body.GotoTop()
}

func workedExample(item trainingItem) string {
	return fmt.Sprintf("%s\n\nGold labels: %s\n%s", item.text, item.gold.description(), item.explanation)
}

func (m *app) title() string {
	switch m.screen {
	case nameScreen:
		return "Track A annotator"
	case practiceScreen:
		return fmt.Sprintf("Practice • Item %d of %d in this round",
			len(m.practice.Answers)+1, len(m.practice.Pending))
	case reviewScreen:
		return "Practice • Round review"
	case exampleScreen:
		return fmt.Sprintf("Worked example %d of %d", m.example+1, len(m.pack.examples))
	case practiceDoneScreen:
		return "Practice • Complete"
	case readyScreen:
		return "Live annotation • Ready"
	case liveScreen:
		return fmt.Sprintf("Live annotation • Summary %d of %d", len(m.live.rows)+1, len(m.live.order))
	case doneScreen:
		return "Live annotation • Complete"
	}
	return ""
}

func (m *app) footer() string {
	var steps string
	switch m.screen {
	case nameScreen:
		steps = m.nameInput.View() + "\nEnter: continue   Ctrl+C: quit"
	case practiceScreen, liveScreen:
		choices := make([]string, len(emotions))
		for i, emotion := range emotions {
			choices[i] = fmt.Sprintf("%d [%s] %s", i+1, mark(m.answer.has(i)), emotion)
		}
		steps = strings.Join(choices, "   ")
		steps += fmt.Sprintf("\n0 [%s] No target emotion", mark(m.explicitNone))
		if m.screen == liveScreen {
			steps += fmt.Sprintf("   r [%s] Needs review", mark(m.needsReview))
		} else {
			steps += "   e: worked examples"
		}
		steps += "\nEnter: submit   ↑/↓ or PgUp/PgDn: scroll   q: quit"
	case reviewScreen:
		steps = "Enter: continue   e: worked examples   ↑/↓ or PgUp/PgDn: scroll   q: quit"
	case exampleScreen:
		steps = "←/→: browse   ↑/↓ or PgUp/PgDn: scroll   e/Esc: back   q: quit"
	case readyScreen:
		steps = "Enter: start or resume   q: quit"
	case practiceDoneScreen, doneScreen:
		steps = "q: quit"
	}
	if m.notice != "" {
		steps = displayText(m.notice) + "\n" + steps
	}
	return lipgloss.NewStyle().Width(m.width).Render(steps)
}

func mark(value bool) string {
	if value {
		return "x"
	}
	return " "
}

func (m *app) tooSmall() bool { return m.width < 36 || m.height < 14 }

func (m *app) layout() {
	if m.tooSmall() {
		return
	}
	m.nameInput.SetWidth(min(52, m.width-2))
	bodyHeight := max(1, m.height-lipgloss.Height(m.footer())-3)
	if m.body.Width() == m.width && m.body.Height() == bodyHeight {
		return
	}
	m.body.SetWidth(m.width)
	m.body.SetHeight(bodyHeight)
	m.body.SetYOffset(m.body.YOffset())
}

func (m *app) View() tea.View {
	if m.tooSmall() {
		view := tea.NewView("Enlarge the terminal\n(minimum 36×14).\nCtrl+C: quit")
		view.AltScreen = true
		return view
	}
	title := lipgloss.NewStyle().Bold(true).Render(m.title())
	view := tea.NewView(title + "\n\n" + m.body.View() + "\n" + m.footer())
	view.AltScreen = true
	return view
}

func (m *app) logTiming() error {
	if m.liveStart.IsZero() {
		return nil
	}
	end := m.liveEnd
	if end.IsZero() {
		end = time.Now()
	}
	if err := m.live.logTiming(m.liveStart, end, len(m.live.rows)-m.startingRows); err != nil {
		return fmt.Errorf("save timing to %s: %w", m.live.timingPath, err)
	}
	return nil
}
