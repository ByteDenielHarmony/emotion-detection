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
    (project / "reports/results").mkdir(parents=True)
    (project / "reports/results/main.tex").write_text("synthetic report")
    shutil.copyfile(SCRIPT, project / SCRIPT.name)
    return project


def install_compiler(project: Path, body: str) -> None:
    compiler = project / ".tools/tectonic/tectonic"
    compiler.parent.mkdir(parents=True)
    compiler.write_text("#!/bin/sh\nset -eu\n" + body)
    compiler.chmod(0o755)


def test_report_build_from_another_directory(tmp_path: Path) -> None:
    project = make_project(tmp_path)
    install_compiler(
        project,
        'printf "%s\\n" "$PWD" "$@" > invocation.txt\n'
        'printf "synthetic PDF" > "$3/main.pdf"\n',
    )

    result = subprocess.run(
        [SHELL, str(project / SCRIPT.name), "--only-cached"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    build = project / "reports/build"
    assert (build / "report.pdf").read_text() == "synthetic PDF"
    assert not (build / "main.pdf").exists()
    assert str(build / "report.pdf") in result.stdout
    assert (project / "reports/results/invocation.txt").read_text().splitlines() == [
        str(project / "reports/results"),
        "--keep-logs",
        "--outdir",
        str(build),
        "--only-cached",
        "main.tex",
    ]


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
