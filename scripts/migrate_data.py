"""Merge legacy data directories into canonical root data without overwrites."""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from agent.config import REPO_ROOT, workspace_dir


def build_plan(
    sources: Iterable[Path],
    destination: Path,
) -> dict[str, list[tuple[Path, Path]]]:
    """Plan missing copies and report differing destination conflicts."""
    plan: dict[str, list[tuple[Path, Path]]] = {
        "copy": [],
        "same": [],
        "conflicts": [],
    }
    destination = destination.resolve()
    for source in sources:
        source = source.resolve()
        if not source.is_dir() or source == destination:
            continue
        for src in sorted(path for path in source.rglob("*") if path.is_file()):
            dest = destination / src.relative_to(source)
            if not dest.exists():
                plan["copy"].append((src, dest))
            elif dest.is_file() and filecmp.cmp(src, dest, shallow=False):
                plan["same"].append((src, dest))
            else:
                plan["conflicts"].append((src, dest))
    return plan


def migrate(
    sources: Iterable[Path],
    destination: Path,
    *,
    apply: bool = False,
) -> dict[str, object]:
    """Dry-run or apply an idempotent, no-overwrite migration."""
    plan = build_plan(sources, destination)
    result: dict[str, object] = {**plan, "backup": None}
    if not apply or not plan["copy"]:
        return result

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    backup = destination.with_name(f"{destination.name}.backup-{stamp}")
    if destination.exists():
        shutil.copytree(destination, backup)
    else:
        backup.mkdir(parents=True)
    result["backup"] = backup

    for src, dest in plan["copy"]:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(src, dest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply missing-file copies after creating a timestamped backup.",
    )
    args = parser.parse_args()

    destination = workspace_dir()
    sources = [REPO_ROOT / "backend" / "data", REPO_ROOT / "data"]
    result = migrate(sources, destination, apply=args.apply)
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"{mode}: destination={destination}")
    print(f"missing files: {len(result['copy'])}")
    print(f"identical files: {len(result['same'])}")
    print(f"conflicts (not overwritten): {len(result['conflicts'])}")
    if result["backup"]:
        print(f"backup: {result['backup']}")
    if not args.apply:
        print("No files changed. Re-run with --apply to migrate.")


if __name__ == "__main__":
    main()
