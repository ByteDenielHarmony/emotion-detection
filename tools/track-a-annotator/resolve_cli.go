package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	tea "charm.land/bubbletea/v2"
	"github.com/gofrs/flock"
)

const resolveUsage = "track-a-annotator resolve --annotator-a A.csv --annotator-b B.csv --ai AI.csv --output RESOLVED.csv BATCH.csv"

func runResolve(args []string) error {
	flags := flag.NewFlagSet("track-a-annotator resolve", flag.ContinueOnError)
	a := flags.String("annotator-a", "", "annotations from the first human annotator")
	b := flags.String("annotator-b", "", "annotations from the second human annotator")
	ai := flags.String("ai", "", "AI assessments, including explanations")
	output := flags.String("output", "", "resolved CSV to create or resume")
	flags.Usage = func() {
		fmt.Fprintln(flags.Output(), "Usage:", resolveUsage)
		flags.PrintDefaults()
	}
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if flags.NArg() != 1 || *a == "" || *b == "" || *ai == "" || *output == "" {
		return fmt.Errorf("specify the batch, all three assessments, and an output path; see resolve --help")
	}
	batchPath := flags.Arg(0)
	input, err := loadResolutionInput(batchPath, [3]string{*a, *b, *ai})
	if err != nil {
		return err
	}
	path, err := filepath.Abs(*output)
	if err != nil {
		return err
	}
	if err := checkResolutionPaths(path, []string{batchPath, *a, *b, *ai}); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	lock := flock.New(path+".lock", flock.SetPermissions(0o600))
	locked, err := lock.TryLock()
	if err != nil {
		return fmt.Errorf("lock resolution output: %w", err)
	}
	if !locked {
		return fmt.Errorf("another resolution session is using %s", path)
	}
	defer lock.Close()
	session, err := openResolution(path, input)
	if err != nil {
		return err
	}
	_, err = tea.NewProgram(newResolutionApp(session)).Run()
	return err
}

func checkResolutionPaths(output string, inputs []string) error {
	for _, path := range inputs {
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		for _, dest := range []string{output, output + ".inputs.json", output + ".lock"} {
			target, err := os.Stat(dest)
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			if err != nil {
				return err
			}
			if os.SameFile(info, target) {
				return fmt.Errorf("resolution output or companion file would overwrite input %q", path)
			}
		}
	}
	return nil
}
