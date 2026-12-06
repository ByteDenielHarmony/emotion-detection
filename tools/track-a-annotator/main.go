package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	tea "charm.land/bubbletea/v2"
	"github.com/gofrs/flock"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "track-a-annotator:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	if len(args) > 0 && args[0] == "resolve" {
		return runResolve(args[1:])
	}
	flags := flag.NewFlagSet("track-a-annotator", flag.ContinueOnError)
	packPath := flags.String("training-pack", "", "CSV of practice items and worked examples (required)")
	practiceOnly := flags.Bool("practice-only", false, "run practice without a live subset CSV")
	stateDir := flags.String("state-dir", "", "local directory for profile and results (default: OS user config directory)")
	flags.Usage = func() {
		fmt.Fprintln(flags.Output(), "Usage: track-a-annotator --training-pack PACK.csv [--state-dir DIR] SUBSET.csv")
		fmt.Fprintln(flags.Output(), "       track-a-annotator --practice-only --training-pack PACK.csv [--state-dir DIR]")
		fmt.Fprintln(flags.Output(), "       "+resolveUsage)
		flags.PrintDefaults()
	}
	if err := flags.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if *packPath == "" {
		return fmt.Errorf("specify --training-pack PACK.csv; see --help")
	}
	var batch *liveBatch
	if *practiceOnly {
		if flags.NArg() != 0 {
			return fmt.Errorf("--practice-only does not take a SUBSET.csv argument; see --help")
		}
	} else {
		if flags.NArg() != 1 {
			return fmt.Errorf("specify one SUBSET.csv or use --practice-only; see --help")
		}
		subsetPath := flags.Arg(0)
		input, err := loadSubset(subsetPath)
		if err != nil {
			return fmt.Errorf("subset %q: %w", subsetPath, err)
		}
		batch = &liveBatch{
			name:  strings.TrimSuffix(filepath.Base(subsetPath), filepath.Ext(subsetPath)),
			input: input,
		}
	}
	pack, err := loadPack(*packPath)
	if err != nil {
		return fmt.Errorf("training pack %q: %w", *packPath, err)
	}
	dir := *stateDir
	if dir == "" {
		configDir, err := os.UserConfigDir()
		if err != nil {
			return fmt.Errorf("locate user config directory (or pass --state-dir): %w", err)
		}
		dir = filepath.Join(configDir, "track-a-annotator")
	}
	dir, err = filepath.Abs(dir)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	lock := flock.New(filepath.Join(dir, "session.lock"), flock.SetPermissions(0o600))
	locked, err := lock.TryLock()
	if err != nil {
		return fmt.Errorf("lock state directory %s: %w", dir, err)
	}
	if !locked {
		return fmt.Errorf("another annotator session is using %s", dir)
	}
	defer lock.Close()

	model, err := newApp(dir, pack, batch)
	if err != nil {
		return err
	}
	_, runErr := tea.NewProgram(model).Run()
	return errors.Join(runErr, model.logTiming())
}
