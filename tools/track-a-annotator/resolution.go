package main

import (
	"fmt"
	"slices"
)

type decisionSource int

const (
	noDecision decisionSource = iota
	annotatorA
	annotatorB
	aiAssessment
	humanConsensus
)

var decisionNames = [...]string{"", "annotator_a", "annotator_b", "ai", "consensus"}
var aiHeader = append(slices.Clone(annotationHeader), "explanation")
var resolutionHeader = append(slices.Clone(annotationHeader), "source")

type assessment struct {
	answer      labels
	needsReview bool
	explanation string
}

type resolutionItem struct {
	sample
	assessments [3]assessment
}

func (item resolutionItem) assessment(source decisionSource) assessment {
	if source == humanConsensus {
		source = annotatorA
	}
	return item.assessments[source-annotatorA]
}

func (item resolutionItem) needsDecision() bool {
	a, b := item.assessments[0], item.assessments[1]
	return a.answer != b.answer || a.needsReview || b.needsReview
}

type resolutionFingerprints struct {
	Batch       string    `json:"batch"`
	Assessments [3]string `json:"assessments_a_b_ai"`
}

type resolutionInput struct {
	items        []resolutionItem
	fingerprints resolutionFingerprints
}

func loadResolutionInput(batchPath string, assessmentPaths [3]string) (resolutionInput, error) {
	batch, err := loadSubset(batchPath)
	if err != nil {
		return resolutionInput{}, fmt.Errorf("batch %q: %w", batchPath, err)
	}
	input := resolutionInput{fingerprints: resolutionFingerprints{Batch: batch.digest}}
	indexes := make(map[string]int, len(batch.samples))
	for i, item := range batch.samples {
		input.items = append(input.items, resolutionItem{sample: item})
		indexes[item.id] = i
	}
	for i, path := range assessmentPaths {
		digest, err := input.joinAssessments(path, indexes, annotatorA+decisionSource(i))
		if err != nil {
			return resolutionInput{}, fmt.Errorf("assessment %q: %w", path, err)
		}
		input.fingerprints.Assessments[i] = digest
	}
	return input, nil
}

func (input *resolutionInput) joinAssessments(path string, indexes map[string]int, source decisionSource) (string, error) {
	table, digest, err := readInput(path)
	if err != nil {
		return "", err
	}
	header := annotationHeader
	if source == aiAssessment {
		header = aiHeader
	}
	if !slices.Equal(table.header, header) {
		return "", fmt.Errorf("expected columns %v", header)
	}
	seen := make([]bool, len(input.items))
	for _, row := range table.rows {
		index, ok := indexes[row[0]]
		if !ok {
			return "", fmt.Errorf("ID %q is not in the batch", row[0])
		}
		if seen[index] {
			return "", fmt.Errorf("duplicate ID %q", row[0])
		}
		var result assessment
		for i, value := range row[1:len(annotationHeader)] {
			if !isBinary(value) {
				return "", fmt.Errorf("%s for ID %q must be 0 or 1", header[i+1], row[0])
			}
			if i == len(emotions) {
				result.needsReview = value == "1"
			} else if value == "1" {
				result.answer |= 1 << i
			}
		}
		if source == aiAssessment {
			result.explanation = displayText(row[len(annotationHeader)])
		}
		input.items[index].assessments[source-annotatorA] = result
		seen[index] = true
	}
	for i, ok := range seen {
		if !ok {
			return "", fmt.Errorf("missing assessment for ID %q", input.items[i].id)
		}
	}
	return digest, nil
}

type resolutionSession struct {
	path    string
	items   []resolutionItem
	queue   []int
	choices []decisionSource
}

func openResolution(path string, input resolutionInput) (*resolutionSession, error) {
	session := &resolutionSession{path: path, items: input.items}
	for i, item := range session.items {
		if item.needsDecision() {
			session.queue = append(session.queue, i)
		}
	}
	var fingerprints resolutionFingerprints
	metaPath := path + ".inputs.json"
	found, err := readJSON(metaPath, &fingerprints)
	if err != nil {
		return nil, err
	}
	if found && fingerprints != input.fingerprints {
		return nil, fmt.Errorf("batch or assessments differ from the saved inputs in %s", metaPath)
	}
	rows, err := readSavedCSV(path, resolutionHeader)
	if err != nil {
		return nil, err
	}
	if rows != nil {
		if !found {
			return nil, fmt.Errorf("resolution CSV exists but %s is missing", metaPath)
		}
		if err := session.restore(rows); err != nil {
			return nil, fmt.Errorf("resume %s: %w", path, err)
		}
		return session, nil
	}
	if !found {
		if err := writeJSON(metaPath, input.fingerprints); err != nil {
			return nil, fmt.Errorf("save resolution inputs: %w", err)
		}
	}
	if err := writeCSV(path, resolutionHeader, session.rows(nil)); err != nil {
		return nil, fmt.Errorf("save agreed annotations: %w", err)
	}
	return session, nil
}

func (s *resolutionSession) restore(rows [][]string) error {
	for _, row := range rows {
		source := decisionSource(slices.Index(decisionNames[:], row[len(resolutionHeader)-1]))
		if source == humanConsensus {
			continue
		}
		if source < annotatorA || source > aiAssessment {
			return fmt.Errorf("invalid resolution source for ID %q", row[0])
		}
		if s.complete() || row[0] != s.current().id {
			return fmt.Errorf("unexpected resolved ID %q", row[0])
		}
		s.choices = append(s.choices, source)
	}
	if !slices.EqualFunc(rows, s.rows(s.choices), slices.Equal[[]string]) {
		return fmt.Errorf("saved labels do not match the recorded choices and agreed annotations")
	}
	return nil
}

func (s *resolutionSession) complete() bool { return len(s.choices) == len(s.queue) }

func (s *resolutionSession) current() resolutionItem { return s.items[s.queue[len(s.choices)]] }

func (s *resolutionSession) submit(source decisionSource) error {
	if s.complete() || source < annotatorA || source > aiAssessment {
		return fmt.Errorf("no pending item or invalid resolution source")
	}
	choices := append(s.choices, source)
	if err := writeCSV(s.path, resolutionHeader, s.rows(choices)); err != nil {
		return err
	}
	s.choices = choices
	return nil
}

func (s *resolutionSession) rows(choices []decisionSource) [][]string {
	rows := make([][]string, 0, len(s.items)-len(s.queue)+len(choices))
	next := 0
	for _, item := range s.items {
		source := humanConsensus
		if item.needsDecision() {
			if next >= len(choices) {
				continue
			}
			source = choices[next]
			next++
		}
		assessment := item.assessment(source)
		row := append([]string{item.id}, assessment.answer.columns()...)
		rows = append(rows, append(row, binary(assessment.needsReview), decisionNames[source]))
	}
	return rows
}
