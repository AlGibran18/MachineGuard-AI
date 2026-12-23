import subprocess

import pytest

pytest.importorskip("dulwich")

from src.source_revision import has_uncommitted_changes, source_revision


def git(repository, *arguments):
    return subprocess.check_output(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *arguments], cwd=repository, text=True,
    ).strip()


@pytest.fixture
def repository(tmp_path):
    path = tmp_path / "checkout"
    (path / "package").mkdir(parents=True)
    git(path, "init", "--quiet")
    (path / ".gitignore").write_text("*.db\ncache/\n!keep.db\n")
    (path / "tracked.txt").write_text("original\n")
    (path / "package" / "module.py").write_text("VALUE = 1\n")
    git(path, "add", "--all")
    git(path, "commit", "--quiet", "--message", "Initial")
    return path


def staged_only(path):
    (path / "tracked.txt").write_text("staged\n")
    git(path, "add", "tracked.txt")
    (path / "tracked.txt").write_text("original\n")


def ignored(path):
    (path / "cache").mkdir()
    (path / "cache" / "value.txt").write_text("cached")
    (path / "tracking.db").write_text("ignored")


CHANGES = {
    "clean": (lambda path: None, False),
    "ignored files": (ignored, False),
    "touched without a change": (lambda path: (path / "tracked.txt").write_text("original\n"), False),
    "modified": (lambda path: (path / "tracked.txt").write_text("changed\n"), True),
    "same size edit": (lambda path: (path / "package" / "module.py").write_text("VALUE = 2\n"), True),
    "staged then restored on disk": (staged_only, True),
    "deleted": (lambda path: (path / "tracked.txt").unlink(), True),
    "staged deletion": (lambda path: git(path, "rm", "--quiet", "tracked.txt"), True),
    "renamed": (lambda path: git(path, "mv", "tracked.txt", "renamed.txt"), True),
    "untracked": (lambda path: (path / "package" / "new.py").write_text("NEW = 1\n"), True),
    "unignored file": (lambda path: (path / "keep.db").write_text("tracked by rule"), True),
    "executable bit": (lambda path: (path / "tracked.txt").chmod(0o755), True),
}


@pytest.mark.parametrize("name", CHANGES)
def test_matches_git_for_working_tree_changes(repository, name):
    change, expected = CHANGES[name]
    change(repository)
    assert bool(git(repository, "status", "--porcelain")) is expected
    assert has_uncommitted_changes(repository) is expected
    assert source_revision(repository) == git(repository, "rev-parse", "HEAD")


def test_ignores_executable_bits_when_git_does(repository):
    git(repository, "config", "core.filemode", "false")
    (repository / "tracked.txt").chmod(0o755)
    assert not git(repository, "status", "--porcelain")
    assert not has_uncommitted_changes(repository)


def test_reads_detached_packed_and_nested_checkouts(repository, tmp_path):
    first = git(repository, "rev-parse", "HEAD")
    git(repository, "commit", "--quiet", "--allow-empty", "--message", "Second")
    git(repository, "gc", "--quiet")
    git(repository, "pack-refs", "--all")
    assert source_revision(repository / "package") == git(repository, "rev-parse", "HEAD") != first

    clone = tmp_path / "clone"
    git(tmp_path, "clone", "--quiet", "--depth", "1", f"file://{repository}", str(clone))
    assert source_revision(clone) == git(repository, "rev-parse", "HEAD")
    assert not has_uncommitted_changes(clone)
    git(repository, "switch", "--quiet", "--detach", first)
    assert source_revision(repository) == first


def test_rejects_a_missing_checkout_and_an_empty_repository(tmp_path):
    with pytest.raises(ValueError, match="not a Git checkout"):
        source_revision(tmp_path)
    git(tmp_path, "init", "--quiet")
    with pytest.raises(ValueError, match="no commits"):
        source_revision(tmp_path)
