# SPDX-FileCopyrightText: Copyright (c) 2026 Deepak Jain
# SPDX-License-Identifier: Apache-2.0

"""Fail when a workflow references an Action or runner by a floating name.

External Actions must be pinned to a full commit SHA with the release it came
from in a trailing comment, for example:

    uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1

The same Action must resolve to one pin across every workflow, and runner
labels must name an explicit OS version instead of a ``-latest`` alias.
Local reusable workflows (``./.github/workflows/...``) are exempt: they are
part of this repository and move with it.
"""

import re
import sys
from pathlib import Path

USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)\s*(?:#\s*(v[0-9][^\s]*))?\s*$")
RUNS_ON = re.compile(r"^\s*runs-on:\s*(.+?)\s*$")
SHA = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
LATEST_LABEL = re.compile(r"\b(?:ubuntu|windows|macos)-latest\b")


def check_file(path, pins, problems):
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        where = f"{path}:{number}"
        runs_on = RUNS_ON.match(line)
        if runs_on and LATEST_LABEL.search(runs_on.group(1)):
            problems.append(
                f"{where}: runner label {runs_on.group(1)!r} floats; "
                "name an explicit OS version"
            )
        match = USES.match(line)
        if not match:
            continue
        reference, version = match.groups()
        if reference.startswith(("./", "../")):
            continue
        if reference.startswith("docker://"):
            _, _, digest = reference.partition("@")
            if not DIGEST.match(digest):
                problems.append(f"{where}: {reference} is not pinned by digest")
            continue
        action, _, revision = reference.partition("@")
        if not SHA.match(revision):
            problems.append(
                f"{where}: {reference} is not pinned to a full commit SHA"
            )
            continue
        if not version:
            problems.append(
                f"{where}: {reference} has no version comment, "
                "for example '# v1.2.3'"
            )
        pin = (revision, version)
        if action in pins and pins[action] != pin:
            problems.append(
                f"{where}: {action} is pinned to {pin}, "
                f"but another workflow pins it to {pins[action]}"
            )
        pins.setdefault(action, pin)


def main(argv):
    roots = [Path(arg) for arg in argv[1:]] or [Path(".github/workflows")]
    files = []
    for root in roots:
        if root.is_dir():
            files.extend(sorted(root.glob("*.yml")))
            files.extend(sorted(root.glob("*.yaml")))
        else:
            files.append(root)
    if not files:
        print("no workflow files found", file=sys.stderr)
        return 1
    pins, problems = {}, []
    for path in files:
        check_file(path, pins, problems)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print(f"{len(problems)} floating workflow reference(s)", file=sys.stderr)
        return 1
    print(f"{len(pins)} pinned Action(s) across {len(files)} workflow(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
