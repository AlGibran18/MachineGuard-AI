"""Create, list, and revoke the API keys of MachineGuard. The API stores only the SHA-256 digest of each key."""

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


KEY_HEADER = "X-API-Key"
KEYS_FILE = "MACHINEGUARD_API_KEYS_FILE"
CLIENT_KEY_FILE = "MACHINEGUARD_API_KEY_FILE"
GUEST_KEY_FILE = "MACHINEGUARD_GUEST_KEY_FILE"
CLIENT_KEYS_DIRECTORY = "MACHINEGUARD_CLIENT_KEYS_DIR"
NAME = r"^[a-z0-9][a-z0-9-]{0,39}$"
Name = Annotated[str, Field(pattern=NAME)]


class KeyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    name: Name
    role: Literal["viewer", "guest", "operator"]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    requests_per_minute: int | None = Field(default=None, ge=1)


class KeyFile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    keys: list[KeyRecord]

    @model_validator(mode="after")
    def check_unique(self) -> "KeyFile":
        for values in ([key.name for key in self.keys], [key.sha256 for key in self.keys]):
            if len(values) != len(set(values)):
                raise ValueError("Key names and digests must be unique.")
        return self


def digest(key: bytes) -> str:
    # A random 256-bit key cannot be guessed from its digest, so a slow password hash is not needed.
    return hashlib.sha256(key).hexdigest()


def read_keys(path: Path) -> list[KeyRecord]:
    return KeyFile.model_validate_json(path.read_bytes()).keys


def client_headers(variable: str = CLIENT_KEY_FILE) -> dict[str, str]:
    """Return the key header of this client, or nothing when the API runs without keys."""
    path = os.getenv(variable)
    if not path:
        return {}
    key = Path(path).read_text(encoding="ascii").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{20,}", key):
        raise ValueError("The API key file does not contain a valid key.")
    return {KEY_HEADER: key}


def write_private(path: Path, text: str) -> None:
    """Replace the file in one step, so a running API never reads a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            file.write(text)
        os.replace(temporary, path)
    except BaseException:
        os.unlink(temporary)
        raise


def write_keys(path: Path, keys: list[KeyRecord]) -> None:
    document = KeyFile(keys=keys).model_dump(exclude_none=True)
    write_private(path, json.dumps(document, indent=2) + "\n")


def create_key(path: Path, name: str, role: str, requests_per_minute: int | None = None) -> str:
    keys = read_keys(path) if path.exists() else []
    if any(record.name == name for record in keys):
        raise ValueError(f"The key {name} already exists. Choose a new name, then revoke the old key.")
    key = f"mg_{secrets.token_urlsafe(32)}"
    record = KeyRecord(name=name, role=role, sha256=digest(key.encode()), requests_per_minute=requests_per_minute)
    write_keys(path, [*keys, record])
    return key


def revoke_key(path: Path, name: str) -> None:
    keys = read_keys(path)
    remaining = [record for record in keys if record.name != name]
    if len(remaining) == len(keys):
        raise ValueError(f"The key {name} does not exist.")
    write_keys(path, remaining)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys-file", type=Path, default=os.getenv(KEYS_FILE) or None)
    parser.add_argument("--client-keys", type=Path, default=os.getenv(CLIENT_KEYS_DIRECTORY) or None)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", help="Create a key and print it once")
    create.add_argument("name")
    create.add_argument("--role", choices=("viewer", "guest", "operator"), required=True)
    create.add_argument("--requests-per-minute", type=int)
    create.add_argument("--client", metavar="NAME", help="Save the key for a MachineGuard client instead of printing it")
    commands.add_parser("list", help="List the names, roles, and limits")
    commands.add_parser("revoke", help="Revoke a key").add_argument("name")
    args = parser.parse_args()
    if args.keys_file is None:
        parser.error(f"Set --keys-file or {KEYS_FILE}.")

    if args.command == "create":
        if args.client and (args.client_keys is None or not re.fullmatch(NAME, args.client)):
            parser.error(f"--client needs a lowercase name and --client-keys or {CLIENT_KEYS_DIRECTORY}.")
        key = create_key(args.keys_file, args.name, args.role, args.requests_per_minute)
        if args.client:
            write_private(args.client_keys / args.client, key + "\n")
            print(f"Created the {args.role} key {args.name} and saved it for {args.client}.")
        else:
            print(f"Created the {args.role} key {args.name}. It is shown only once.", file=sys.stderr)
            print(key)
    elif args.command == "revoke":
        revoke_key(args.keys_file, args.name)
        print(f"Revoked the key {args.name}.")
    else:
        for record in read_keys(args.keys_file):
            print(f"{record.name}\t{record.role}\t{record.requests_per_minute or 'default'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
