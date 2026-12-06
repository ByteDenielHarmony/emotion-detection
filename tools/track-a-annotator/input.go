package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/csv"
	"fmt"
	"os"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"
)

var emotions = [...]string{"anger", "fear", "joy", "sadness", "surprise"}

// Each bit records the presence of one emotion, in the order above.
type labels uint

const allLabels labels = 1<<len(emotions) - 1

func (l labels) has(index int) bool {
	return l&(1<<index) != 0
}

func (l labels) columns() []string {
	values := make([]string, len(emotions))
	for i := range emotions {
		values[i] = binary(l.has(i))
	}
	return values
}

func (l labels) description() string {
	var selected []string
	for i := range emotions {
		if l.has(i) {
			selected = append(selected, emotionName(i))
		}
	}
	if len(selected) == 0 {
		return "No target emotion"
	}
	return strings.Join(selected, ", ")
}

func emotionName(index int) string {
	name := emotions[index]
	return strings.ToUpper(name[:1]) + name[1:]
}

func binary(value bool) string {
	if value {
		return "1"
	}
	return "0"
}

func isBinary(value string) bool { return value == "0" || value == "1" }

type sample struct {
	id          string
	text        string
	translation string
}

const translationColumn = "translated_text"

type trainingItem struct {
	sample
	gold        labels
	explanation string
}

type trainingPack struct {
	digest      string
	practiceIDs []string
	practice    map[string]trainingItem
	examples    []trainingItem
}

type subset struct {
	digest       string
	sourceDigest string
	samples      []sample
}

type csvTable struct {
	header []string
	rows   [][]string
}

func parseCSV(data []byte) (csvTable, error) {
	if !utf8.Valid(data) {
		return csvTable{}, fmt.Errorf("CSV must be UTF-8")
	}
	reader := csv.NewReader(bytes.NewReader(bytes.TrimPrefix(data, []byte("\ufeff"))))
	records, err := reader.ReadAll()
	if err != nil {
		return csvTable{}, err
	}
	if len(records) == 0 {
		return csvTable{}, fmt.Errorf("CSV has no header")
	}
	return csvTable{header: records[0], rows: records[1:]}, nil
}

func (t csvTable) columnIndexes(required ...string) (map[string]int, error) {
	indexes := make(map[string]int, len(t.header))
	for i, column := range t.header {
		if _, exists := indexes[column]; exists {
			return nil, fmt.Errorf("duplicate column %q", column)
		}
		indexes[column] = i
	}
	for _, column := range required {
		if _, exists := indexes[column]; !exists {
			return nil, fmt.Errorf("missing column %q", column)
		}
	}
	return indexes, nil
}

// Fingerprint the original CSV records so changes to the optional translation
// do not start a new annotation session.
func (t csvTable) sourceDigest(indexes map[string]int) string {
	hash := sha256.New()
	writer := csv.NewWriter(hash)
	index, translated := indexes[translationColumn]
	write := func(row []string) {
		if translated {
			row = slices.Concat(row[:index], row[index+1:])
		}
		// The hash writer never returns an error.
		_ = writer.Write(row)
	}
	write(t.header)
	for _, row := range t.rows {
		write(row)
	}
	writer.Flush()
	return fmt.Sprintf("%x", hash.Sum(nil))
}

func readInput(path string) (csvTable, string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return csvTable{}, "", err
	}
	table, err := parseCSV(data)
	return table, fmt.Sprintf("%x", sha256.Sum256(data)), err
}

func readSample(row []string, indexes map[string]int, ids map[string]bool) (sample, error) {
	id := row[indexes["id"]]
	text := row[indexes["text"]]
	if id == "" || strings.TrimSpace(id) != id || strings.ContainsFunc(id, unicode.IsControl) {
		return sample{}, fmt.Errorf("invalid ID %q", id)
	}
	if ids[id] {
		return sample{}, fmt.Errorf("duplicate ID %q", id)
	}
	if strings.TrimSpace(displayText(text)) == "" {
		return sample{}, fmt.Errorf("empty text for ID %q", id)
	}
	item := sample{id: id, text: text}
	if index, ok := indexes[translationColumn]; ok {
		item.translation = displayText(row[index])
		if strings.TrimSpace(item.translation) == "" {
			item.translation = ""
		}
	}
	ids[id] = true
	return item, nil
}

func loadSubset(path string) (subset, error) {
	table, digest, err := readInput(path)
	if err != nil {
		return subset{}, err
	}
	indexes, err := table.columnIndexes("id", "text")
	if err != nil {
		return subset{}, err
	}
	if len(table.rows) == 0 {
		return subset{}, fmt.Errorf("subset has no samples")
	}
	result := subset{digest: digest, sourceDigest: table.sourceDigest(indexes)}
	ids := make(map[string]bool, len(table.rows))
	for i, row := range table.rows {
		item, err := readSample(row, indexes, ids)
		if err != nil {
			return subset{}, fmt.Errorf("data record %d: %w", i+1, err)
		}
		result.samples = append(result.samples, item)
	}
	return result, nil
}

func loadPack(path string) (trainingPack, error) {
	table, digest, err := readInput(path)
	if err != nil {
		return trainingPack{}, err
	}
	required := append([]string{"kind", "id", "text", "explanation"}, emotions[:]...)
	indexes, err := table.columnIndexes(required...)
	if err != nil {
		return trainingPack{}, err
	}
	pack := trainingPack{digest: digest, practice: make(map[string]trainingItem)}
	ids := make(map[string]bool)
	texts := make(map[string]string)
	for i, row := range table.rows {
		item, err := readSample(row, indexes, ids)
		if err != nil {
			return trainingPack{}, fmt.Errorf("data record %d: %w", i+1, err)
		}
		textKey := strings.ToLower(strings.Join(strings.Fields(displayText(item.text)), " "))
		if other, exists := texts[textKey]; exists {
			return trainingPack{}, fmt.Errorf("training IDs %q and %q have duplicate text", other, item.id)
		}
		texts[textKey] = item.id
		training := trainingItem{sample: item, explanation: row[indexes["explanation"]]}
		if strings.TrimSpace(displayText(training.explanation)) == "" {
			return trainingPack{}, fmt.Errorf("missing explanation for training ID %q", item.id)
		}
		for i, emotion := range emotions {
			value := row[indexes[emotion]]
			if !isBinary(value) {
				return trainingPack{}, fmt.Errorf("%s for training ID %q must be 0 or 1", emotion, item.id)
			}
			if value == "1" {
				training.gold |= 1 << i
			}
		}
		switch row[indexes["kind"]] {
		case "practice":
			pack.practiceIDs = append(pack.practiceIDs, item.id)
			pack.practice[item.id] = training
		case "example":
			pack.examples = append(pack.examples, training)
		default:
			return trainingPack{}, fmt.Errorf("kind for training ID %q must be practice or example", item.id)
		}
	}
	if len(pack.practiceIDs) != 35 || len(pack.examples) != 15 {
		return trainingPack{}, fmt.Errorf(
			"need 35 practice items and 15 worked examples; got %d and %d",
			len(pack.practiceIDs), len(pack.examples),
		)
	}
	return pack, nil
}

// Keep line breaks while preventing input text from controlling the terminal.
func displayText(text string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r == '\n':
			return r
		case r == '\t':
			return ' '
		case unicode.IsControl(r):
			return -1
		default:
			return r
		}
	}, text)
}
