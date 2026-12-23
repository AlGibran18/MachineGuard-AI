"""Read the source commit and working tree state without the git executable."""

import os
import stat
from pathlib import Path

from dulwich import porcelain
from dulwich.errors import NotGitRepository
from dulwich.repo import Repo


def _open(repository: Path) -> Repo:
    try:
        return Repo.discover(str(repository))
    except NotGitRepository as error:
        raise ValueError(f"{repository} is not a Git checkout.") from error


def _mode_changed(repo: Repo) -> bool:
    """Compare executable bits, which dulwich does not include in its status."""
    if not repo.get_config_stack().get_boolean((b"core",), b"filemode", True):
        return False
    root = os.fsencode(repo.path)
    for path, entry in repo.open_index().items():
        if stat.S_ISREG(entry.mode):
            try:
                current = os.lstat(os.path.join(root, path)).st_mode
            except FileNotFoundError:
                return True
            if bool(entry.mode & stat.S_IXUSR) != bool(current & stat.S_IXUSR):
                return True
    return False


def source_revision(repository: Path) -> str:
    """Return the commit checked out in the repository, like git rev-parse HEAD."""
    with _open(repository) as repo:
        try:
            return repo.head().decode("ascii")
        except KeyError as error:
            raise ValueError(f"{repository} has no commits.") from error


def has_uncommitted_changes(repository: Path) -> bool:
    """Report staged, unstaged, or untracked files, like a nonempty git status --porcelain."""
    with _open(repository) as repo:
        status = porcelain.status(repo)
        return bool(any(status.staged.values()) or status.unstaged or status.untracked) or _mode_changed(repo)
