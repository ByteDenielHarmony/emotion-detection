package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"github.com/charmbracelet/x/ansi"
)

func TestResolutionJoinsDecidesAndResumes(t *testing.T) {
	dir := t.TempDir()
	batch, paths := resolutionFixture(t, dir)
	input, err := loadResolutionInput(batch, paths)
	if err != nil {
		t.Fatal(err)
	}
	output := filepath.Join(dir, "resolved.csv")
	session, err := openResolution(output, input)
	if err != nil {
		t.Fatal(err)
	}
	if len(session.queue) != 3 || session.current().id != "clash" {
		t.Fatal("expected human disagreements and human-flagged items in batch order")
	}
	m := newResolutionApp(session)
	resize(m, 36, 14)
	frame := ansi.Strip(m.View().Content)
	for _, text := range []string{"Original clash", "A: Anger", "B: Fear", "AI: No target emotion !"} {
		if !strings.Contains(frame, text) {
			t.Fatalf("compact resolution is missing %q:\n%s", text, frame)
		}
	}
	assertFrameSize(t, m)
	press(m, tea.KeyEnter)
	if !m.notice.warning || len(session.choices) != 0 {
		t.Fatal("submission without a choice was accepted")
	}
	press(m, 't', 'e')
	if m.screen != resolutionExplanationScreen || !strings.Contains(ansi.Strip(m.View().Content), "AI gives no label") {
		t.Fatal("AI explanation is inaccessible")
	}
	press(m, tea.KeyEscape)
	if m.screen != resolutionScreen || m.body.content != "Первый спор" {
		t.Fatal("closing the explanation changed the displayed translation")
	}
	press(m, ' ', tea.KeyEnd, ' ', tea.KeyTab)
	frame = ansi.Strip(m.View().Content)
	if strings.Count(frame, "(*)") != 1 || !strings.Contains(frame, "(*) AI: No target emotion !") {
		t.Fatalf("expected one selected radio option:\n%s", frame)
	}
	assertFrameSize(t, m)
	press(m, tea.KeyEnter)
	if m.decisionFocus != aiAssessment || !m.controls.reading || m.decision != noDecision ||
		m.translated || session.current().id != "flagged" {
		t.Fatal("adjudication did not keep focus and clear the decision on the next original")
	}
	rows, err := readSavedCSV(output, resolutionHeader)
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{
		{"same", "0", "0", "1", "0", "0", "0", "consensus"},
		{"clash", "0", "0", "0", "0", "0", "1", "ai"},
	}
	if !slices.EqualFunc(rows, want, slices.Equal[[]string]) {
		t.Fatalf("rows after first decision = %v, want %v", rows, want)
	}

	session, err = openResolution(output, input)
	if err != nil {
		t.Fatal(err)
	}
	m = newResolutionApp(session)
	press(m, tea.KeyDown, ' ', tea.KeyEnter)
	if session.current().id != "other" || m.decisionFocus != annotatorB || m.decision != noDecision {
		t.Fatal("resume did not restore the next pending item and advance with new focus")
	}
	resize(m, 100, 14)
	assertFrameSize(t, m)
	press(m, tea.KeyHome, ' ', tea.KeyEnter)
	if m.screen != resolutionDoneScreen {
		t.Fatal("the last decision did not open completion")
	}
	rows, err = readSavedCSV(output, resolutionHeader)
	if err != nil {
		t.Fatal(err)
	}
	want = append(want, []string{"flagged", "0", "0", "0", "0", "0", "0", "annotator_b"},
		[]string{"other", "0", "0", "0", "1", "0", "0", "annotator_a"})
	if !slices.EqualFunc(rows, want, slices.Equal[[]string]) {
		t.Fatalf("final rows = %v, want %v", rows, want)
	}
	session, err = openResolution(output, input)
	if err != nil || !session.complete() {
		t.Fatalf("completed resolution did not resume: %v", err)
	}
	input.fingerprints.Assessments[2] = "changed"
	if _, err := openResolution(output, input); err == nil || !strings.Contains(err.Error(), "differ") {
		t.Fatalf("expected changed inputs to block resume, got %v", err)
	}
}

func TestResolutionRejectsInvalidInputs(t *testing.T) {
	dir := t.TempDir()
	batch, paths := resolutionFixture(t, dir)
	original, err := os.ReadFile(paths[0])
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, old, updated, want string
	}{
		{"unknown ID", "clash,1,", "unknown,1,", "not in the batch"},
		{"duplicate ID", "clash,1,", "same,1,", "duplicate ID"},
		{"missing ID", "clash,1,0,0,0,0,0\n", "", "missing assessment"},
		{"non-binary label", "clash,1,", "clash,2,", "anger for ID"},
		{"wrong header", "needs_review", "review", "expected columns"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			writeFixture(t, paths[0], strings.Replace(string(original), tc.old, tc.updated, 1))
			if _, err := loadResolutionInput(batch, paths); err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("expected %q, got %v", tc.want, err)
			}
		})
	}
	writeFixture(t, paths[0], string(original))
	if err := run([]string{"resolve", "--annotator-a", paths[0], "--annotator-b", paths[1],
		"--ai", paths[2], "--output", paths[0], batch}); err == nil || !strings.Contains(err.Error(), "overwrite input") {
		t.Fatalf("expected input overwrite to be rejected, got %v", err)
	}
}

func TestFailedResolutionSaveKeepsChoice(t *testing.T) {
	dir := t.TempDir()
	batch, paths := resolutionFixture(t, dir)
	input, err := loadResolutionInput(batch, paths)
	if err != nil {
		t.Fatal(err)
	}
	session, err := openResolution(filepath.Join(dir, "resolved.csv"), input)
	if err != nil {
		t.Fatal(err)
	}
	m := newResolutionApp(session)
	press(m, tea.KeyDown, ' ')
	path := session.path
	session.path = dir // Atomic replacement of a directory must fail.
	press(m, tea.KeyEnter)
	if m.decision != annotatorB || len(session.choices) != 0 ||
		!strings.Contains(m.notice.text.content, "Could not save your decision") {
		t.Fatal("failed save advanced the queue or lost the selected source")
	}
	session.path = path
	press(m, tea.KeyEnter)
	if len(session.choices) != 1 || session.choices[0] != annotatorB {
		t.Fatal("retry did not save exactly one decision")
	}
}

func resolutionFixture(t *testing.T, dir string) (string, [3]string) {
	t.Helper()
	batch := filepath.Join(dir, "batch.csv")
	paths := [3]string{filepath.Join(dir, "a.csv"), filepath.Join(dir, "b.csv"), filepath.Join(dir, "ai.csv")}
	writeFixture(t, batch, "id,text,translated_text\n"+
		"same,Agreed summary,\nclash,Original clash,Первый спор\n"+
		"flagged,Unclear summary,\nother,Other sample,\n")
	human := strings.Join(annotationHeader, ",") + "\n"
	writeFixture(t, paths[0], human+"flagged,0,0,0,0,0,1\nother,0,0,0,1,0,0\nclash,1,0,0,0,0,0\nsame,0,0,1,0,0,0\n")
	writeFixture(t, paths[1], human+"other,1,1,1,1,1,1\nsame,0,0,1,0,0,0\nflagged,0,0,0,0,0,0\nclash,0,1,0,0,0,0\n")
	writeFixture(t, paths[2], strings.Join(aiHeader, ",")+"\n"+
		"clash,0,0,0,0,0,1,\"AI gives no label.\nThe wording is ambiguous.\"\n"+
		"same,1,0,0,0,0,0,AI-only difference.\nflagged,0,0,0,0,0,0,No cue.\nother,0,0,0,1,0,0,Sadness.\n")
	return batch, paths
}

func writeFixture(t *testing.T, path, contents string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
		t.Fatal(err)
	}
}
