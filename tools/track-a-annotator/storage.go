package main

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/natefinch/atomic"
)

type profile struct {
	Name string `json:"name"`
}

func validName(name string) bool {
	return name != "" && strings.TrimSpace(name) == name && utf8.RuneCountInString(name) <= 64 &&
		!strings.ContainsFunc(name, unicode.IsControl)
}

func readJSON(path string, value any) (bool, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	if err := json.Unmarshal(data, value); err != nil {
		return false, fmt.Errorf("read %s: %w", path, err)
	}
	return true, nil
}

func writeJSON(path string, value any) error {
	data, err := json.Marshal(value)
	if err != nil {
		return err
	}
	return atomic.WriteFile(path, bytes.NewReader(append(data, '\n')))
}

type practiceState struct {
	Pending []string `json:"pending"`
	// Store answers before grading, so a restart resumes the current round.
	Answers []labels `json:"answers"`
	// Older state files did not record the round number.
	Round int `json:"round,omitempty"`
}

func loadPractice(path string, pack trainingPack) (practiceState, error) {
	var state practiceState
	found, err := readJSON(path, &state)
	if err != nil {
		return practiceState{}, err
	}
	if !found {
		return practiceState{Pending: slices.Clone(pack.practiceIDs), Round: 1}, nil
	}
	if state.Pending == nil || len(state.Answers) > len(state.Pending) || state.Round < 0 {
		return practiceState{}, fmt.Errorf("invalid practice round in %s", path)
	}
	lastIndex := -1
	for _, id := range state.Pending {
		index := slices.Index(pack.practiceIDs, id)
		if index <= lastIndex {
			return practiceState{}, fmt.Errorf("unexpected practice item %q in %s", id, path)
		}
		lastIndex = index
	}
	for _, answer := range state.Answers {
		if answer > allLabels {
			return practiceState{}, fmt.Errorf("invalid practice answer in %s", path)
		}
	}
	return state, nil
}

func (s practiceState) complete() bool { return len(s.Pending) == 0 }

func (s practiceState) roundFinished() bool { return len(s.Answers) == len(s.Pending) }

type practiceFeedback struct {
	position int
	item     trainingItem
	answer   labels
}

// Called only after all the pending items have an answer.
func (s practiceState) review(pack trainingPack) ([]practiceFeedback, practiceState) {
	feedback := make([]practiceFeedback, 0, len(s.Pending))
	next := practiceState{Pending: make([]string, 0, len(s.Pending)), Round: s.Round}
	for i, id := range s.Pending {
		item := pack.practice[id]
		answer := s.Answers[i]
		feedback = append(feedback, practiceFeedback{position: i + 1, item: item, answer: answer})
		if answer != item.gold {
			next.Pending = append(next.Pending, id)
		}
	}
	if next.Round > 0 && !next.complete() {
		next.Round++
	}
	return feedback, next
}

var annotationHeader = append(append([]string{"id"}, emotions[:]...), "needs_review")
var timingHeader = []string{"started_at_utc", "ended_at_utc", "elapsed_seconds", "submitted"}

type savedOrder struct {
	Annotator         string   `json:"annotator"`
	Fingerprint       string   `json:"fingerprint"`
	SourceFingerprint string   `json:"source_fingerprint,omitempty"`
	IDs               []string `json:"ids"`
}

func (s savedOrder) matches(input subset) bool {
	if s.SourceFingerprint != "" {
		return s.SourceFingerprint == input.sourceDigest
	}
	// Legacy sessions saved the raw CSV hash. Some original CSVs can be
	// reconstructed exactly by removing the translation column.
	return s.Fingerprint == input.digest ||
		(input.sourceDigest != "" && s.Fingerprint == input.sourceDigest)
}

type liveSession struct {
	path       string
	timingPath string
	order      []sample
	rows       [][]string
}

func filenamePart(text, fallback string) string {
	var slug strings.Builder
	separator := false
	for _, char := range strings.ToLower(text) {
		if !('a' <= char && char <= 'z' || '0' <= char && char <= '9') {
			separator = slug.Len() > 0
			continue
		}
		if separator {
			slug.WriteByte('_')
			separator = false
		}
		slug.WriteRune(char)
		if slug.Len() >= 48 {
			break
		}
	}
	if slug.Len() == 0 {
		return fallback
	}
	return slug.String()
}

func loadLive(stateDir, subsetName, name string, input subset) (*liveSession, error) {
	slug := filenamePart(subsetName, "subset")
	dir := filepath.Join(stateDir, "annotations", "subset-"+slug)
	base := filepath.Join(dir, slug+"_"+filenamePart(name, "annotator"))
	session := &liveSession{path: base + ".csv", timingPath: base + "_sessions.csv"}
	orderPath := filepath.Join(dir, "order.json")
	var saved savedOrder
	found, err := readJSON(orderPath, &saved)
	if err != nil {
		return nil, err
	}
	rows, err := readSavedCSV(session.path, annotationHeader)
	if err != nil {
		return nil, err
	}
	if !found {
		if rows != nil {
			return nil, fmt.Errorf("the saved CSV exists but %s is missing", orderPath)
		}
		saved = savedOrder{
			Annotator: name, Fingerprint: input.digest, SourceFingerprint: input.sourceDigest,
			IDs: make([]string, len(input.samples)),
		}
		for i, item := range input.samples {
			saved.IDs[i] = item.id
		}
		rand.Shuffle(len(saved.IDs), func(i, j int) {
			saved.IDs[i], saved.IDs[j] = saved.IDs[j], saved.IDs[i]
		})
		if err := os.MkdirAll(dir, 0o700); err != nil {
			return nil, err
		}
		if err := writeJSON(orderPath, saved); err != nil {
			return nil, fmt.Errorf("save shuffle order: %w", err)
		}
	}
	if saved.Annotator != name || !saved.matches(input) {
		return nil, fmt.Errorf("annotator or subset differs from the saved session in %s", dir)
	}
	if len(saved.IDs) != len(input.samples) || len(rows) > len(saved.IDs) {
		return nil, fmt.Errorf("saved order or progress in %s does not match the subset size", dir)
	}
	byID := make(map[string]sample, len(input.samples))
	for _, item := range input.samples {
		byID[item.id] = item
	}
	for _, id := range saved.IDs {
		item, ok := byID[id]
		if !ok {
			return nil, fmt.Errorf("invalid or duplicate ID %q in %s", id, orderPath)
		}
		session.order = append(session.order, item)
		delete(byID, id)
	}
	for i, row := range rows {
		if row[0] != saved.IDs[i] {
			return nil, fmt.Errorf("unexpected ID %q at data record %d in %s", row[0], i+1, session.path)
		}
		for _, value := range row[1:] {
			if !isBinary(value) {
				return nil, fmt.Errorf("non-binary label or review flag at data record %d in %s", i+1, session.path)
			}
		}
	}
	if saved.SourceFingerprint == "" && input.sourceDigest != "" {
		saved.SourceFingerprint = input.sourceDigest
		if err := writeJSON(orderPath, saved); err != nil {
			return nil, fmt.Errorf("save source fingerprint: %w", err)
		}
	}
	session.rows = rows
	return session, nil
}

func (s *liveSession) complete() bool { return len(s.rows) == len(s.order) }

func (s *liveSession) submit(answer labels, needsReview bool) error {
	item := s.order[len(s.rows)]
	row := append(append([]string{item.id}, answer.columns()...), binary(needsReview))
	rows := append(s.rows, row)
	if err := writeCSV(s.path, annotationHeader, rows); err != nil {
		return err
	}
	s.rows = rows
	return nil
}

func (s *liveSession) logTiming(start, end time.Time, submitted int) error {
	rows, err := readSavedCSV(s.timingPath, timingHeader)
	if err != nil {
		return err
	}
	row := []string{
		start.UTC().Format(time.RFC3339Nano),
		end.UTC().Format(time.RFC3339Nano),
		strconv.FormatFloat(end.Sub(start).Seconds(), 'f', 3, 64),
		strconv.Itoa(submitted),
	}
	return writeCSV(s.timingPath, timingHeader, append(rows, row))
}

func readSavedCSV(path string, expectedHeader []string) ([][]string, error) {
	data, err := os.ReadFile(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	table, err := parseCSV(data)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	if !slices.Equal(table.header, expectedHeader) {
		return nil, fmt.Errorf("unexpected columns in %s", path)
	}
	// A non-nil empty slice distinguishes a header-only file from a missing file.
	return table.rows, nil
}

func writeCSV(path string, header []string, rows [][]string) error {
	var data bytes.Buffer
	writer := csv.NewWriter(&data)
	if err := writer.Write(header); err != nil {
		return err
	}
	if err := writer.WriteAll(rows); err != nil {
		return err
	}
	return atomic.WriteFile(path, &data)
}
