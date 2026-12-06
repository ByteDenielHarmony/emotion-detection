package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"
)

func TestPracticeAndLiveResume(t *testing.T) {
	dir := t.TempDir()
	pack := testPack(t, dir)
	input := subset{
		digest:  "pilot-digest",
		samples: []sample{{id: "100", text: "First live summary"}, {id: "101", text: "Second live summary"}},
	}
	launch := func(input subset) *app {
		t.Helper()
		m, err := newApp(dir, pack, &liveBatch{name: "webis_tldr_pilot", input: input})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	m := launch(input)
	if m.screen != nameScreen {
		t.Fatal("first launch did not prompt for a name")
	}
	m.nameInput.SetValue("Alex")
	press(m, tea.KeyEnter)
	if m.screen != practiceScreen {
		t.Fatal("live annotation was unlocked before practice")
	}

	toggleControl(m, 0)
	press(m, 'e')
	if m.screen != exampleScreen || !strings.Contains(m.examples.content, "Gold labels:") ||
		strings.Contains(m.examples.content, "Your answer:") {
		t.Fatal("worked example did not show standalone gold feedback")
	}
	press(m, tea.KeyEnd, tea.KeyEscape)
	if m.screen != practiceScreen || m.controls.answer != 1 {
		t.Fatal("opening worked examples changed the practice draft")
	}
	press(m, tea.KeyEnter) // First item requires both anger and joy.
	if m.screen != practiceScreen || !strings.Contains(m.body.content, "Practice text 02") ||
		strings.Contains(m.body.content, "Gold labels:") {
		t.Fatal("incorrect answer did not advance without giving feedback")
	}
	m = launch(input)
	if m.profile.Name != "Alex" || len(m.practice.Answers) != 1 || m.screen != practiceScreen {
		t.Fatal("annotator or round position was lost after restart")
	}
	for _, id := range pack.practiceIDs[1:] {
		answer(m, pack.practice[id].gold)
	}
	review := ansi.Strip(m.View().Content)
	details := ansi.Strip(m.body.content)
	if m.screen != reviewScreen || !strings.Contains(review, "Correct: 34") ||
		!strings.Contains(review, "To retry: 1") || !strings.Contains(review, "Round accuracy: 97%") ||
		!strings.Contains(details, "Practice text 01") || strings.Contains(details, "Practice text 02") ||
		!strings.Contains(details, "Your answer: Anger\nGold labels: Anger, Joy") ||
		!strings.Contains(details, "Explanation 01") {
		t.Fatal("default review did not explain the missed answer")
	}
	press(m, 'f')
	missed, _, found := strings.Cut(ansi.Strip(m.body.content), "Item 02")
	if !found || !strings.Contains(missed, "Your answer: Anger\nGold labels: Anger, Joy") ||
		!strings.Contains(missed, "Explanation 01") ||
		!strings.Contains(m.body.content, "Practice text 02") || !strings.Contains(m.body.content, "Explanation 02") {
		t.Fatal("all-items review did not preserve feedback in item order")
	}
	press(m, tea.KeyEnd)
	reviewTop := m.body.top
	press(m, 'e', tea.KeyHome, tea.KeyEscape)
	if m.body.top != reviewTop || !m.reviewAll {
		t.Fatal("worked examples changed the review position or filter")
	}
	press(m, 'f')
	if strings.Contains(m.body.content, "Practice text 02") || !strings.Contains(m.body.content, "Practice text 01") {
		t.Fatal("toggling back did not restore the missed-only list")
	}
	focused := m.controls.focused
	press(m, tea.KeyEnter)
	if m.screen != practiceScreen || len(m.practice.Pending) != 1 ||
		m.practice.Pending[0] != pack.practiceIDs[0] || m.practice.Round != 2 ||
		m.body.content != "Practice text 01" || m.controls != (annotationControls{focused: focused}) {
		t.Fatal("retry round did not show the missed item with a blank answer and no feedback")
	}
	m = launch(input)
	if !strings.Contains(ansi.Strip(m.View().Content), "Round 2") {
		t.Fatal("round number was lost after restart")
	}
	answer(m, 5)
	if m.screen != reviewScreen || m.reviewAll || !strings.Contains(m.body.content, "No missed items") {
		t.Fatal("the full multi-label answer was not accepted")
	}
	press(m, 'f')
	if !strings.Contains(ansi.Strip(m.body.content), "Gold labels: Anger, Joy") {
		t.Fatal("the all-items view did not show feedback after a correct retry")
	}
	press(m, tea.KeyEnter)
	m = launch(input)
	if m.screen != readyScreen {
		t.Fatal("practice completion did not survive restart")
	}
	press(m, tea.KeyEnter)
	if m.screen != liveScreen {
		t.Fatalf("live did not open: %s", m.notice.text.content)
	}
	order := slices.Clone(m.live.order)
	press(m, tea.KeyEnter)
	if len(m.live.rows) != 0 || !strings.Contains(m.notice.text.content, "choose No target emotion") {
		t.Fatal("an unset answer was accepted as an all-negative answer")
	}
	toggleControl(m, reviewControl)
	press(m, tea.KeyEnter)
	if len(m.live.rows) != 0 || !m.controls.needsReview {
		t.Fatal("review by itself was accepted as an answer")
	}
	answer(m, 5)
	csv, err := os.ReadFile(m.live.path)
	if err != nil {
		t.Fatal(err)
	}
	want := "id,anger,fear,joy,sadness,surprise,needs_review\n" + order[0].id + ",1,0,1,0,0,1\n"
	if string(csv) != want {
		t.Fatalf("live CSV = %q, want %q", csv, want)
	}
	if err := m.logTiming(); err != nil {
		t.Fatal(err)
	}
	m = launch(input)
	press(m, tea.KeyEnter)
	if !slices.Equal(m.live.order, order) || len(m.live.rows) != 1 ||
		m.body.content != order[1].text {
		t.Fatal("live order or position was lost after restart")
	}
	answer(m, 0)
	if m.screen != doneScreen {
		t.Fatalf("live did not complete: %s", m.notice.text.content)
	}
	if err := m.logTiming(); err != nil {
		t.Fatal(err)
	}
	csv, err = os.ReadFile(m.live.path)
	if err != nil {
		t.Fatal(err)
	}
	want += order[1].id + ",0,0,0,0,0,0\n"
	if string(csv) != want {
		t.Fatalf("final live CSV = %q, want %q", csv, want)
	}
	timing, err := readSavedCSV(m.live.timingPath, timingHeader)
	if err != nil {
		t.Fatal(err)
	}
	if len(timing) != 2 || timing[0][3] != "1" || timing[1][3] != "1" {
		t.Fatalf("timing rows = %v, want two sessions with one submission each", timing)
	}

	input.digest = "edited"
	m = launch(input)
	press(m, tea.KeyEnter)
	if m.screen != readyScreen || !strings.Contains(m.notice.text.content, "differs from the saved session") {
		t.Fatal("edited input was allowed to resume the old session")
	}
}

func TestPracticeOnlyPreservesProgressForLiveMode(t *testing.T) {
	dir := t.TempDir()
	pack := testPack(t, dir)
	launch := func(batch *liveBatch) *app {
		t.Helper()
		m, err := newApp(dir, pack, batch)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	m := launch(nil)
	m.nameInput.SetValue("Alex")
	press(m, tea.KeyEnter)
	for _, id := range pack.practiceIDs {
		answer(m, pack.practice[id].gold)
	}
	if m.screen != reviewScreen {
		t.Fatal("practice-only mode skipped the final review")
	}
	press(m, tea.KeyEnter, tea.KeyEnter)
	if m.screen != practiceDoneScreen || m.live != nil {
		t.Fatal("practice-only mode did not stop at practice completion")
	}
	if err := m.logTiming(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "annotations")); !os.IsNotExist(err) {
		t.Fatalf("expected no live annotation artifacts; stat error = %v", err)
	}
	if got := launch(nil).screen; got != practiceDoneScreen {
		t.Fatalf("practice-only restart opened screen %v instead of practice completion", got)
	}
	batch := &liveBatch{
		name:  "pilot",
		input: subset{digest: "pilot-digest", samples: []sample{{id: "1", text: "Test summary"}}},
	}
	if got := launch(batch).screen; got != readyScreen {
		t.Fatalf("live launch did not recognize saved practice completion; screen = %v", got)
	}
}

func TestFailedLiveSaveKeepsDraftAndPosition(t *testing.T) {
	dir := t.TempDir()
	pack := testPack(t, dir)
	input := subset{digest: "pilot-digest", samples: []sample{{id: "1", text: strings.Repeat("Long text here.\n", 50)}}}
	if err := writeJSON(filepath.Join(dir, "profile.json"), profile{Name: "Alex"}); err != nil {
		t.Fatal(err)
	}
	if err := writeJSON(filepath.Join(dir, "practice-"+pack.digest+".json"), practiceState{
		Pending: []string{},
	}); err != nil {
		t.Fatal(err)
	}
	m, err := newApp(dir, pack, &liveBatch{name: "pilot", input: input})
	if err != nil {
		t.Fatal(err)
	}
	press(m, tea.KeyEnter)
	if m.screen != liveScreen {
		t.Fatalf("live did not open: %s", m.notice.text.content)
	}
	// A directory at the destination forces the final file replacement to fail.
	if err := os.Mkdir(m.live.path, 0o700); err != nil {
		t.Fatal(err)
	}
	toggleControl(m, 0)
	toggleControl(m, 1)
	toggleControl(m, reviewControl)
	press(m, tea.KeyPgDown, tea.KeyTab)
	before := m.controls
	top := m.body.top
	press(m, tea.KeyEnter)
	if m.screen != liveScreen || len(m.live.rows) != 0 || m.controls != before ||
		m.body.top != top || !strings.Contains(m.notice.text.content, "Could not save your answer") {
		t.Fatal("failed save advanced the session or discarded the draft")
	}
	if err := os.Remove(m.live.path); err != nil {
		t.Fatal(err)
	}
	press(m, tea.KeyEnter)
	if m.screen != doneScreen || len(m.live.rows) != 1 {
		t.Fatalf("retry did not save exactly one answer: %s", m.notice.text.content)
	}
}

func TestSubsetInput(t *testing.T) {
	path := filepath.Join(t.TempDir(), "pilot.csv")
	data := "\ufeffmetadata,text,translated_text,id\r\n" +
		"hidden,\"First line,\r\nsecond line\",\"Primera línea,\r\nsegunda línea\",one\r\n" +
		"hidden,No translation,   ,two\r\n"
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	input, err := loadSubset(path)
	if err != nil {
		t.Fatal(err)
	}
	want := []sample{
		{id: "one", text: "First line,\nsecond line", translation: "Primera línea,\nsegunda línea"},
		{id: "two", text: "No translation"},
	}
	if !slices.Equal(input.samples, want) {
		t.Fatalf("subset = %v, want %v", input.samples, want)
	}
	data += "hidden,Other text,,one\r\n"
	if err := os.WriteFile(path, []byte(data), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := loadSubset(path); err == nil || !strings.Contains(err.Error(), "duplicate ID") {
		t.Fatalf("expected duplicate ID error, got %v", err)
	}
}

func TestResumeWithAddedTranslations(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "pilot.csv")
	load := func(contents string) subset {
		t.Helper()
		if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
			t.Fatal(err)
		}
		input, err := loadSubset(path)
		if err != nil {
			t.Fatal(err)
		}
		return input
	}
	original := load("id,text\none,First\ntwo,Second\n")
	session, err := loadLive(dir, "pilot", "Alex", original)
	if err != nil {
		t.Fatal(err)
	}
	if err := session.submit(1, false); err != nil {
		t.Fatal(err)
	}
	orderPath := filepath.Join(filepath.Dir(session.path), "order.json")
	var saved savedOrder
	if found, err := readJSON(orderPath, &saved); err != nil || !found {
		t.Fatalf("read fixture order: found = %v, err = %v", found, err)
	}
	saved.SourceFingerprint = "" // Simulate an existing session from before translations.
	if err := writeJSON(orderPath, saved); err != nil {
		t.Fatal(err)
	}

	translated := "id,text,translated_text\none,First,Primero\ntwo,Second,Segundo\n"
	resumed, err := loadLive(dir, "pilot", "Alex", load(translated))
	if err != nil {
		t.Fatal(err)
	}
	for i, item := range resumed.order {
		if item.id != session.order[i].id || item.translation == "" {
			t.Fatal("translation did not load with the existing shuffle order")
		}
	}
	if len(resumed.rows) != 1 || !slices.Equal(resumed.rows[0], session.rows[0]) {
		t.Fatal("translation changed the saved labels")
	}
	if _, err := loadLive(dir, "pilot", "Alex", load(strings.Replace(translated, "Primero", "Una", 1))); err != nil {
		t.Fatalf("updating just a translation should be allowed: %v", err)
	}
	if _, err := loadLive(dir, "pilot", "Alex", load(strings.Replace(translated, "First", "Edited", 1))); err == nil {
		t.Fatal("changing the original text should still prevent resuming")
	}
}

func testPack(t *testing.T, dir string) trainingPack {
	t.Helper()
	path := filepath.Join(dir, "training.csv")
	header := []string{"kind", "id", "text", "anger", "fear", "joy", "sadness", "surprise", "explanation"}
	choices := []labels{5, 0, 2, 8, 16, 1, 4}
	var rows [][]string
	for i := 1; i <= 50; i++ {
		kind := "practice"
		if i > 35 {
			kind = "example"
		}
		row := []string{kind, fmt.Sprint(i), fmt.Sprintf("Practice text %02d", i)}
		row = append(row, choices[(i-1)%len(choices)].columns()...)
		rows = append(rows, append(row, fmt.Sprintf("Explanation %02d", i)))
	}
	if err := writeCSV(path, header, rows); err != nil {
		t.Fatal(err)
	}
	pack, err := loadPack(path)
	if err != nil {
		t.Fatal(err)
	}
	return pack
}

func press(m *app, keys ...rune) {
	for _, key := range keys {
		m.Update(tea.KeyPressMsg{Code: key})
	}
}

func answer(m *app, labels labels) {
	if labels == 0 {
		toggleControl(m, noEmotionControl)
	}
	for i := range emotions {
		if labels.has(i) {
			toggleControl(m, i)
		}
	}
	press(m, tea.KeyEnter)
}

func toggleControl(m *app, control int) {
	press(m, tea.KeyHome)
	for _, row := range controlRows(m.controlColumns, m.screen == liveScreen) {
		if column := slices.Index(row, control); column >= 0 {
			for range column {
				press(m, tea.KeyRight)
			}
			press(m, ' ')
			return
		}
		press(m, tea.KeyDown)
	}
	panic("test attempted to toggle an unavailable control")
}
