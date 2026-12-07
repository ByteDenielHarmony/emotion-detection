"""Network-free checks for the report build wrapper, using a fake compiler."""

import shutil
import subprocess
from pathlib import Path

import pytest

SHELL = shutil.which("sh")
pytestmark = pytest.mark.skipif(SHELL is None, reason="POSIX shell is required")
SCRIPT = Path(__file__).resolve().parents[1] / "compile-report.sh"


def make_project(tmp_path: Path) -> Path:
    project = tmp_path / "project with spaces"
    for stage in ("stage1", "stage2"):
        source = project / "reports/results" / stage
        source.mkdir(parents=True)
        (source / "main.tex").write_text("synthetic report")
    shutil.copyfile(SCRIPT, project / SCRIPT.name)
    return project


def install_compiler(project: Path, body: str) -> None:
    compiler = project / ".tools/tectonic/tectonic"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nset -eu\n" + body)
    compiler.chmod(0o755)


@pytest.mark.parametrize(
    ("stage_args", "stage", "build_path"),
    [
        ([], "stage1", "reports/build"),
        (["--stage", "1"], "stage1", "reports/build"),
        (["--stage", "2"], "stage2", "reports/build/stage2"),
    ],
)
def test_report_build_from_another_directory(
    tmp_path: Path, stage_args: list[str], stage: str, build_path: str
) -> None:
    project = make_project(tmp_path)
    install_compiler(
        project,
        'printf "%s\\n" "$PWD" "$@" > invocation.txt\n'
        'printf "synthetic PDF" > "$3/main.pdf"\n',
    )

    result = subprocess.run(
        [SHELL, str(project / SCRIPT.name), *stage_args, "--only-cached"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    build = project / build_path
    source = project / "reports/results" / stage
    assert (build / "report.pdf").read_text() == "synthetic PDF"
    assert not (build / "main.pdf").exists()
    assert str(build / "report.pdf") in result.stdout
    assert (source / "invocation.txt").read_text().splitlines() == [
        str(source),
        "--keep-logs",
        "--outdir",
        str(build),
        "--only-cached",
        "main.tex",
    ]


@pytest.mark.parametrize("stage_args", [["--stage"], ["--stage", "3"]])
def test_invalid_stage_explains_usage(tmp_path: Path, stage_args: list[str]) -> None:
    project = make_project(tmp_path)

    result = subprocess.run(
        [SHELL, str(project / SCRIPT.name), *stage_args],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 2
    assert "Usage:" in result.stderr
    assert not (project / "reports/build").exists()


def test_missing_compiler_explains_setup(tmp_path: Path) -> None:
    project = make_project(tmp_path)

    result = subprocess.run(
        [SHELL, str(project / SCRIPT.name)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 1
    assert "Tectonic is missing or not executable" in result.stderr
    assert "README.md" in result.stderr
    assert not (project / "reports/build").exists()


def test_failed_build_preserves_previous_report(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    install_compiler(project, 'printf "partial PDF" > "$3/main.pdf"\nexit 7\n')
    build = project / "reports/build"
    build.mkdir()
    (build / "report.pdf").write_text("previous successful PDF")

    result = subprocess.run(
        [SHELL, str(project / SCRIPT.name)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 7
    assert (build / "report.pdf").read_text() == "previous successful PDF"
    assert "Report:" not in result.stdout
