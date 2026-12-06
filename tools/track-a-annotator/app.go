package main

import (
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"github.com/atotto/clipboard"
)

type screen int

const (
	nameScreen screen = iota
	practiceScreen
	reviewScreen
	exampleScreen
	guidelinesScreen
	practiceDoneScreen
	readyScreen
	liveScreen
	doneScreen
	resolutionScreen
	resolutionExplanationScreen
	resolutionDoneScreen
)

type liveBatch struct {
	name  string
	input subset
}

type app struct {
	stateDir      string
	practicePath  string
	batch         *liveBatch
	pack          trainingPack
	profile       profile
	practice      practiceState
	live          *liveSession
	liveStart     time.Time
	liveEnd       time.Time
	startingRows  int
	resolution    *resolutionSession
	decisionFocus decisionSource
	decision      decisionSource
	aiExplanation scrollArea

	screen            screen
	documentReturn    screen
	controls          annotationControls
	controlColumns    int
	retry             practiceState
	feedback          []practiceFeedback
	reviewAll         bool
	notice            uiNotice
	nameInput         textinput.Model
	body              scrollArea
	alternate         scrollArea
	translated        bool
	writeClipboard    func(string) error
	examples          scrollArea
	guidelines        scrollArea
	russianGuidelines scrollArea
	glyphs            uiGlyphs
	view              tea.View
	width, height     int
}

type uiNotice struct {
	text    scrollArea
	warning bool
}

func newTerminalApp() *app {
	return &app{
		width:          80,
		height:         24,
		glyphs:         terminalGlyphs(),
		writeClipboard: clipboard.WriteAll,
	}
}

func newApp(stateDir string, pack trainingPack, batch *liveBatch) (*app, error) {
	m := newTerminalApp()
	m.stateDir = stateDir
	m.practicePath = filepath.Join(stateDir, "practice-"+pack.digest+".json")
	m.batch = batch
	m.pack = pack
	m.nameInput = textinput.New()
	m.nameInput.CharLimit = 64
	m.nameInput.Prompt = ""
	m.nameInput.SetVirtualCursor(false)
	m.nameInput.SetStyles(textinput.Styles{})
	m.examples.setContent(m.examplesDocument())
	m.guidelines.setContent(guidelinesDocument())
	m.russianGuidelines.setContent(russianGuidelinesDocument())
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
	if found {
		m.showPractice()
	} else {
		m.show(nameScreen)
		m.nameInput.Focus()
	}
	m.render()
	return m, nil
}

func (m *app) Init() tea.Cmd { return nil }

func (m *app) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	defer m.render()
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width, m.height = msg.Width, msg.Height
		return m, nil
	case tea.KeyPressMsg:
		key := msg.String()
		if key == "ctrl+c" {
			return m, tea.Quit
		}
		if m.tooSmall() {
			return m, nil
		}
		if key == "q" && m.screen != nameScreen {
			return m, tea.Quit
		}
		if key == "c" && (m.screen == practiceScreen || m.screen == liveScreen || m.screen == resolutionScreen) {
			text := m.body.content
			if err := m.writeClipboard(text); err != nil {
				return m, tea.SetClipboard(text)
			}
			return m, nil
		}
		if m.handleKey(key) {
			return m, nil
		}
	}
	var cmd tea.Cmd
	if m.screen == nameScreen && !m.tooSmall() {
		m.nameInput, cmd = m.nameInput.Update(msg)
		if m.notice.warning && validName(strings.TrimSpace(m.nameInput.Value())) {
			m.clearNotice()
		}
	}
	return m, cmd
}

func (m *app) handleKey(key string) bool {
	switch m.screen {
	case exampleScreen:
		m.referenceKey(key, "e", &m.examples)
		return true
	case guidelinesScreen:
		m.referenceKey(key, "g", m.currentGuidelines())
		return true
	case resolutionExplanationScreen:
		m.referenceKey(key, "e", &m.aiExplanation)
		return true
	}
	if m.notice.text.content != "" {
		switch key {
		case "alt+up":
			m.notice.text.scroll("up")
			return true
		case "alt+down":
			m.notice.text.scroll("down")
			return true
		}
	}
	if key == "enter" {
		m.confirm()
		return true
	}
	if key == "e" && (m.screen == practiceScreen || m.screen == reviewScreen) {
		m.documentReturn = m.screen
		m.screen = exampleScreen
		return true
	}
	switch m.screen {
	case nameScreen:
		return false
	case practiceScreen, liveScreen:
		if key == "g" {
			m.documentReturn = m.screen
			m.screen = guidelinesScreen
		} else {
			m.annotationKey(key)
		}
	case reviewScreen:
		if key == "f" {
			m.reviewAll = !m.reviewAll
			m.body.setContent(m.reviewDocument())
		} else {
			m.body.scroll(key)
		}
	case resolutionScreen:
		m.resolutionKey(key)
	case doneScreen, resolutionDoneScreen:
		m.body.scroll(key)
	}
	return true
}

func (m *app) referenceKey(key, shortcut string, document *scrollArea) {
	if key == shortcut || key == "esc" {
		m.screen = m.documentReturn
	} else {
		document.scroll(key)
	}
}

func (m *app) confirm() {
	switch m.screen {
	case nameScreen:
		name := strings.TrimSpace(m.nameInput.Value())
		if !validName(name) {
			m.setNotice("Enter a name to continue.", true)
			return
		}
		next := profile{Name: name}
		if err := writeJSON(filepath.Join(m.stateDir, "profile.json"), next); err != nil {
			m.setNotice(fmt.Sprintf("Could not save your name: %v", err), false)
			return
		}
		m.profile = next
		m.nameInput.Blur()
		m.showPractice()
	case readyScreen:
		session, err := loadLive(m.stateDir, m.batch.name, m.profile.Name, m.batch.input)
		if err != nil {
			m.setNotice(fmt.Sprintf("Could not open live annotation: %v", err), false)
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
		m.savePractice(m.retry)
	case resolutionScreen:
		m.submitResolution()
	case practiceScreen, liveScreen:
		if !m.controls.valid() {
			m.setNotice("Select one or more emotions, or choose No target emotion.", true)
			return
		}
		m.submitAnswer()
	}
}

func (m *app) savePractice(next practiceState) {
	if err := writeJSON(m.practicePath, next); err != nil {
		m.setNotice(fmt.Sprintf("Could not save practice progress: %v", err), false)
		return
	}
	m.practice = next
	m.showPractice()
}

func (m *app) submitAnswer() {
	if m.screen == practiceScreen {
		next := m.practice
		next.Answers = append(next.Answers, m.controls.answer)
		m.savePractice(next)
		return
	}
	if err := m.live.submit(m.controls.answer, m.controls.needsReview); err != nil {
		m.setNotice(fmt.Sprintf("Could not save your answer: %v", err), false)
		return
	}
	if m.live.complete() {
		m.liveEnd = time.Now()
		m.show(doneScreen)
	} else {
		m.show(liveScreen)
	}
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
	m.clearNotice()
	m.body = scrollArea{}
	m.alternate = scrollArea{}
	m.translated = false
	switch next {
	case practiceScreen:
		id := m.practice.Pending[len(m.practice.Answers)]
		m.showSample(m.pack.practice[id].sample)
	case reviewScreen:
		m.feedback, m.retry = m.practice.review(m.pack)
		m.reviewAll = false
		m.body.setContent(m.reviewDocument())
	case liveScreen:
		m.showSample(m.live.order[len(m.live.rows)])
	case resolutionScreen:
		item := m.resolution.current()
		m.showSample(item.sample)
		m.decision = noDecision
		explanation := item.assessment(aiAssessment).explanation
		if strings.TrimSpace(explanation) == "" {
			explanation = "No explanation supplied."
		}
		m.aiExplanation.setContent(explanation)
	case doneScreen, resolutionDoneScreen:
		m.body.setContent(m.completionDocument())
		m.body.wrapPath = true
		m.body.centerBefore = 6
	}
}

func (m *app) showSample(item sample) {
	m.controls.answer = 0
	m.controls.explicitNone = false
	m.controls.needsReview = false
	m.body.setContent(displayText(item.text))
	m.alternate.setContent(item.translation)
}

func (m *app) setNotice(message string, warning bool) {
	m.notice.warning = warning
	m.notice.text.setContent(displayText(message))
}

func (m *app) clearNotice() { m.notice = uiNotice{} }

func (m *app) tooSmall() bool { return m.width < 36 || m.height < 14 }

func (m *app) View() tea.View { return m.view }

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
