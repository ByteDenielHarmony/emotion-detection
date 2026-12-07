#!/bin/sh
# Compile the report using the project-local Tectonic installation.
set -eu

project_root=$(CDPATH= cd -P "$(dirname "$0")" && pwd)
tectonic="$project_root/.tools/tectonic/tectonic"
build_dir="$project_root/reports/build"
stage=stage1

if [ "${1:-}" = "--stage" ]; then
    case "${2:-}" in
        1) ;;
        2)
            stage=stage2
            build_dir="$build_dir/stage2"
            ;;
        *)
            printf '%s\n' 'Usage: compile-report.sh [--stage 1|2] [Tectonic options]' >&2
            exit 2
            ;;
    esac
    shift 2
fi

if [ ! -x "$tectonic" ]; then
    printf '%s\n' "Error: Tectonic is missing or not executable: $tectonic" >&2
    printf '%s\n' 'See the LaTeX setup instructions in README.md.' >&2
    exit 1
fi

mkdir -p "$build_dir"
cd "$project_root/reports/results/$stage"
"$tectonic" --keep-logs --outdir "$build_dir" "$@" main.tex
# Publish only after a successful build; retain the previous report on failure.
mv "$build_dir/main.pdf" "$build_dir/report.pdf"
printf 'Report: %s\n' "$build_dir/report.pdf"
