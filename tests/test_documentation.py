import re
from pathlib import Path

import pytest

from src import __version__


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = sorted([
    ROOT / "README.md", ROOT / "CHANGELOG.md", ROOT / "data" / "README.md",
    *(ROOT / "docs").glob("*.md"), *(ROOT / "reports").glob("*.md"),
])
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\]\(([^)\s]+)\)")


def anchors(document):
    headings = re.findall(r"^#{1,6} (.+)$", FENCE.sub("", document.read_text(encoding="utf-8")), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda path: path.relative_to(ROOT).as_posix())
def test_relative_links_resolve(document):
    broken = []
    for link in LINK.findall(FENCE.sub("", document.read_text(encoding="utf-8"))):
        if re.match(r"[a-z]+:", link):
            continue
        path, _, anchor = link.partition("#")
        target = (document.parent / path).resolve() if path else document
        if not target.exists() or (anchor and target.suffix == ".md" and anchor not in anchors(target)):
            broken.append(link)
    assert not broken


def test_repository_tree_lists_current_files():
    guide = (ROOT / "docs" / "DEVELOPMENT.md").read_text(encoding="utf-8")
    tree = re.search(r"^MachineGuard-AI/\n(.+?)^```", guide, re.MULTILINE | re.DOTALL).group(1)
    listed, parents = set(), []
    for line in tree.splitlines():
        match = re.match(r"((?:│   |    )*)(?:├── |└── )(\S+)", line)
        if match:
            depth = len(match.group(1)) // 4
            parents = [*parents[:depth], match.group(2).rstrip("/")]
            listed.add("/".join(parents))
    ignored = {"data/processed"}
    assert not [path for path in listed - ignored if not (ROOT / path).exists()]
    for directory, pattern in (("docs", "*.md"), ("reports", "*"), ("src", "*.py"), ("docker", "*")):
        files = {f"{directory}/{path.name}" for path in (ROOT / directory).glob(pattern) if path.is_file() and path.name != ".gitkeep"}
        assert not files - listed - {"src/__init__.py"}


def test_changelog_describes_the_current_version():
    versions = re.findall(r"^## (\d+\.\d+\.\d+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.MULTILINE)
    assert versions[0] == __version__


def test_api_schemas_report_the_release_version():
    pytest.importorskip("mlflow")
    from src.api import canary, production, staging
    from src.api.app import app

    for application in (app, canary.app, staging.app, production.app):
        assert application.openapi()["info"]["version"] == __version__
