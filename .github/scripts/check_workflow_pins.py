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
BLOCK_SCALAR = re.compile(
    r"^\s*(?:-\s*)?(?:[^:\s][^:]*:\s*)?[|>](?:[+-][0-9]?|[0-9][+-]?)?\s*(?:#.*)?$"
)
JOBS = re.compile(r"^jobs:\s*(?:#.*)?$")


def _opens_quote(value, index):
    # A quote only opens a quoted scalar where YAML allows one to start:
    # at the start of a value or after a mapping, flow or sequence
    # delimiter. An apostrophe inside a plain scalar (Check it's out)
    # is text, not a delimiter.
    previous = value[:index].rstrip()
    return (
        not previous
        or previous[-1] in ":[{,"
        or previous == "-"
        or previous.endswith(" -")
    )


def _outside_quotes(value):
    # Yield (index, char) for characters outside quoted scalars, so
    # delimiters inside quoted text do not split or end a value.
    quote = None
    index = 0
    while index < len(value):
        char = value[index]
        if quote:
            if quote == '"' and char == "\\":
                index += 2
                continue
            if char == quote:
                if quote == "'" and value[index + 1 : index + 2] == "'":
                    index += 2
                    continue
                quote = None
            index += 1
            continue
        if char in "'\"" and _opens_quote(value, index):
            quote = char
            index += 1
            continue
        yield index, char
        index += 1


def strip_yaml_comment(value):
    # A comment starts at a # preceded by whitespace (or at the start of
    # the value) outside quotes; a # inside a quoted string is text.
    for index, char in _outside_quotes(value):
        if char == "#" and (index == 0 or value[index - 1] in " \t"):
            return value[:index].rstrip()
    return value


def check_runner_label(where, value, problems):
    # A trailing YAML comment is not part of the label: a pin annotated
    # "# avoid ubuntu-latest" still names an explicit version.
    value = strip_yaml_comment(value)
    if LATEST_LABEL.search(value):
        problems.append(
            f"{where}: runner label {value!r} floats; "
            "name an explicit OS version"
        )


def block_scalar_content(lines):
    # Lines inside a literal or folded block scalar (run: |, run: >) are
    # string content, not workflow keys, however they are indented.
    content = set()
    parent_indent = None
    content_indent = None
    for index, line in enumerate(lines):
        if parent_indent is not None:
            if not line.strip():
                content.add(index)
                continue
            indent = len(line) - len(line.lstrip())
            if content_indent is None and indent > parent_indent:
                content_indent = indent
            if content_indent is not None and indent >= content_indent:
                content.add(index)
                continue
            parent_indent = content_indent = None
        # A full-line comment creates no scalar, however it ends.
        if BLOCK_SCALAR.match(line) and not line.lstrip().startswith("#"):
            parent_indent = len(line) - len(line.lstrip())
    return content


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


def runner_fields_by_line(lines, content):
    # Runner fields belong to one job: a matrix field another job reads
    # for its runner does not make this job's same-named field a runner.
    visible = [line for index, line in enumerate(lines) if index not in content]
    segments = [visible]
    owner = [None] * len(lines)
    jobs_at = next(
        (index for index, line in enumerate(lines) if JOBS.match(line)), None
    )
    if jobs_at is not None:
        child_indent = None
        starts = []
        jobs_end = len(lines)
        for index in range(jobs_at + 1, len(lines)):
            line = lines[index]
            if index in content or not line.strip():
                continue
            if line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            if indent == 0:
                jobs_end = index
                break
            if child_indent is None:
                child_indent = indent
            if indent == child_indent and MAPPING_KEY.match(line):
                starts.append(index)
        if starts:
            segments = []
            for position, start in enumerate(starts):
                end = (
                    starts[position + 1]
                    if position + 1 < len(starts)
                    else jobs_end
                )
                segments.append(
                    [
                        lines[index]
                        for index in range(start, end)
                        if index not in content
                    ]
                )
                for index in range(start, end):
                    owner[index] = position
    if segments == [visible]:
        owner = [0] * len(lines)
    fields = [runner_matrix_fields(segment) for segment in segments]
    return [
        fields[owner[index]] if owner[index] is not None else set()
        for index in range(len(lines))
    ]


def flow_mapping_fields(value):
    # Split a flow mapping such as {os: [ubuntu-24.04], fixture: [x]} into
    # its top-level fields, so each field can be judged on its own values.
    value = strip_yaml_comment(value.strip())
    if value.startswith("{") and value.endswith("}"):
        value = value[1:-1]
    fields = []
    depth = 0
    start = 0
    for index, char in _outside_quotes(value):
        if char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 0:
            fields.append(value[start:index])
            start = index + 1
    fields.append(value[start:])
    pairs = []
    for field in fields:
        key, separator, rest = field.partition(":")
        if separator:
            pairs.append((key.strip().strip("'\""), rest.strip()))
    return pairs


def flow_uses(line):
    # A flow-style step, - { uses: owner/action@rev } # v1.2.3. Only a
    # top-level uses key counts; the same text inside a quoted run value
    # is shell text, not an Action reference.
    start = re.match(r"^\s*-\s*\{", line)
    if not start:
        return None
    depth = 0
    offset = start.end() - 1
    for relative, char in _outside_quotes(line[offset:]):
        index = offset + relative
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                rest = line[index + 1 :].strip()
                if rest and not rest.startswith("#"):
                    return None
                comment = rest[1:].strip() if rest else None
                inner = line[start.end() : index]
                for key, value in flow_mapping_fields(inner):
                    if key == "uses":
                        return value, comment
                return None
    return None


def check_flow_matrix(where, value, runner_fields, problems):
    # Only the fields runs-on reads can select the runner; a fixture field
    # in the same flow mapping may hold labels that look like runners.
    for key, field_value in flow_mapping_fields(value):
        if key in runner_fields:
            check_runner_label(where, field_value, problems)
        elif key in ("include", "exclude"):
            for entry in re.findall(r"\{[^{}]*\}", field_value):
                for entry_key, entry_value in flow_mapping_fields(entry):
                    if entry_key in runner_fields:
                        check_runner_label(where, entry_value, problems)


def check_file(path, pins, problems):
    lines = path.read_text().splitlines()
    content = block_scalar_content(lines)
    fields_by_line = runner_fields_by_line(lines, content)
    # Indent of an open runs-on block sequence; labels nested under it can
    # feed a job's runner indirectly.
    block_indent = None
    # Open matrix mapping: its indent, the indent of its direct fields, and
    # the field whose values the current lines belong to.
    matrix_indent = None
    field_indent = None
    current_field = None
    # Whether the open block scalar's content is a runner label (a runs-on
    # or runner-matrix value) rather than a script body to ignore.
    scalar_runner = False
    for number, line in enumerate(lines, start=1):
        where = f"{path}:{number}"
        if number - 1 in content:
            if scalar_runner:
                check_runner_label(where, line.strip(), problems)
            continue
        runner_fields = fields_by_line[number - 1]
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
                check_flow_matrix(where, value, runner_fields, problems)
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
        if BLOCK_SCALAR.match(line) and not line.lstrip().startswith("#"):
            key = MAPPING_KEY.match(line)
            scalar_runner = bool(
                runs_on
                or block_indent is not None
                or (
                    matrix_indent is not None
                    and (
                        current_field in runner_fields
                        or (key and key.group(1) in runner_fields)
                    )
                )
            )
        else:
            scalar_runner = False
        match = USES.match(line)
        if match:
            reference, comment = match.groups()
        else:
            flow = flow_uses(line)
            if not flow:
                continue
            reference, comment = flow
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
