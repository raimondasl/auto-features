"""Properties of what `uv build` produces, checked on the source it builds from.

Both were found by an independent check of the 1.0.8 artifacts, and neither shows up in a
run: a wheel built on Windows differed byte-for-byte from one built on Linux, and every type
annotation the package ships was being discarded by downstream type checkers.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "reporadar"


def test_the_package_declares_that_it_is_typed() -> None:
    """PEP 561: without this file, a type checker treats an installed `reporadar` as
    untyped and silently ignores the annotations, however strictly they were checked here."""
    assert (PACKAGE / "py.typed").is_file()


def test_the_readme_links_work_on_pypi_too() -> None:
    """PyPI shows the same file, and a path relative to this repository leads nowhere there."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    targets = re.findall(r"\]\(([^)\s]+)\)", readme)
    assert [t for t in targets if not t.startswith(("https://", "http://", "#"))] == []
    ours = re.findall(r"auto-features/(?:blob|tree)/main/([^)#\s]+)", readme)
    assert ours and [path for path in ours if not (ROOT / path).exists()] == []


def test_py_typed_reaches_the_wheel() -> None:
    """Hatchling ships everything under the package directory, so this holds as long as the
    wheel target stays `packages = ["src/reporadar"]` with no include list that would drop
    a non-.py file."""
    lines = (ROOT / "pyproject.toml").read_text(encoding="utf-8").splitlines()
    # By whole line: a comment sixty lines earlier names this table too.
    start = lines.index("[tool.hatch.build.targets.wheel]") + 1
    settings = []
    for line in lines[start:]:
        if line.startswith("["):
            break
        if line.strip() and not line.lstrip().startswith("#"):
            settings.append(line.strip())
    assert settings == ['packages = ["src/reporadar"]'], (
        f"the wheel target is now {settings}; make sure py.typed is still shipped"
    )


def test_text_files_are_lf_everywhere_so_a_build_is_reproducible() -> None:
    """`.gitattributes` settles the WORKING TREE, which is what the build reads. Without
    `eol=lf`, a Windows checkout gives every file CRLF and the wheel built there differs
    from the Linux one for no reason anybody can see."""
    assert "* text=auto eol=lf" in (ROOT / ".gitattributes").read_text(encoding="utf-8")


@pytest.mark.parametrize("suffix", [".py", ".j2"])
def test_no_source_file_carries_crlf(suffix: str) -> None:
    crlf = [
        str(path.relative_to(ROOT))
        for path in PACKAGE.rglob(f"*{suffix}")
        if "__pycache__" not in path.parts and b"\r\n" in path.read_bytes()
    ]
    assert not crlf, f"CRLF in {crlf[:5]}; a wheel built here would not match a Linux build"
