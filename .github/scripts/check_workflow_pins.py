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

USES = re.compile(r"^\s*-?\s*uses:\s*(\S+)(?:\s+#\s*(.*?))?\s*$")
VERSION = re.compile(r"^v[0-9][^\s]*$")
RUNS_ON = re.compile(r"^(\s*)runs-on:\s*(.*?)\s*$")
MATRIX = re.compile(r"^(\s*)matrix:\s*(.*?)\s*$")
SHA = re.compile(r"^[0-9a-f]{40}$")
DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
LATEST_LABEL = re.compile(r"\b(?:ubuntu|windows|macos)-latest\b")
MATRIX_FIELD = re.compile(r"\bmatrix\.([A-Za-z0-9_-]+)")
MAPPING_KEY = re.compile(r"^\s*-?\s*([A-Za-z0-9_-]+):\s*(.*?)\s*$")


def check_runner_label(where, value, problems):
    if LATEST_LABEL.search(value):
        problems.append(
            f"{where}: runner label {value!r} floats; "
            "name an explicit OS version"
        )


def runner_matrix_fields(lines):
    # Only matrix fields a runs-on value reads can select the runner; other
    # fields may hold unrelated strings that happen to look like labels.
    fields = set()
    block_indent = None
    for line in lines:
        indent = len(line) - len(line.lstrip())
        if block_indent is not None and line.strip() and indent <= block_indent:
            block_indent = None
        runs_on = RUNS_ON.match(line)
        if runs_on:
            fields.update(MATRIX_FIELD.findall(runs_on.group(2)))
            value = runs_on.group(2)
            if not value or (value.startswith("[") and not value.endswith("]")):
                block_indent = len(runs_on.group(1))
        elif block_indent is not None:
            fields.update(MATRIX_FIELD.findall(line))
    return fields


def check_file(path, pins, problems):
    lines = path.read_text().splitlines()
    runner_fields = runner_matrix_fields(lines)
    # Indent of an open runs-on block sequence; labels nested under it can
    # feed a job's runner indirectly.
    block_indent = None
    # Open matrix mapping: its indent, the indent of its direct fields, and
    # the field whose values the current lines belong to.
    matrix_indent = None
    field_indent = None
    current_field = None
    for number, line in enumerate(lines, start=1):
        where = f"{path}:{number}"
        indent = len(line) - len(line.lstrip())
        if block_indent is not None and line.strip() and indent <= block_indent:
            block_indent = None
        if matrix_indent is not None and line.strip() and indent <= matrix_indent:
            matrix_indent = field_indent = current_field = None
        runs_on = RUNS_ON.match(line)
        matrix = MATRIX.match(line)
        if runs_on:
            check_runner_label(where, runs_on.group(2), problems)
            value = runs_on.group(2)
            if not value or (value.startswith("[") and not value.endswith("]")):
                block_indent = len(runs_on.group(1))
        elif matrix:
            value = matrix.group(2)
            if value:
                # Flow mapping: check it only when it defines a field that
                # runs-on reads.
                keys = re.findall(r"([A-Za-z0-9_-]+)\s*:", value)
                if runner_fields.intersection(keys):
                    check_runner_label(where, value, problems)
            else:
                matrix_indent = len(matrix.group(1))
                field_indent = current_field = None
        elif matrix_indent is not None and line.strip():
            key = MAPPING_KEY.match(line)
            if field_indent is None:
                field_indent = indent
            if indent == field_indent and key:
                current_field = key.group(1)
                if current_field in runner_fields:
                    check_runner_label(where, key.group(2), problems)
            elif current_field in ("include", "exclude"):
                # Entries are mappings; check only the keys runs-on reads.
                if key and key.group(1) in runner_fields:
                    check_runner_label(where, key.group(2), problems)
            elif current_field in runner_fields:
                check_runner_label(where, line.strip(), problems)
        elif block_indent is not None:
            check_runner_label(where, line.strip(), problems)
        match = USES.match(line)
        if not match:
            continue
        reference, comment = match.groups()
        reference = reference.strip("'\"")
        version = comment if comment and VERSION.match(comment) else None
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
