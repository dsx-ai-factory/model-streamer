# SPDX-FileCopyrightText: Copyright (c) 2026 Deepak Jain
# SPDX-License-Identifier: Apache-2.0

"""Tests for check_workflow_pins: floating references fail, SHA pins pass."""

import tempfile
import unittest
from pathlib import Path

import check_workflow_pins

SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
OTHER_SHA = "8aa5831fb8d48d8f76594c7ddde61ae58019f550"


class WorkflowPinsTest(unittest.TestCase):
    def check(self, *workflows):
        pins, problems = {}, []
        with tempfile.TemporaryDirectory() as directory:
            for index, text in enumerate(workflows):
                path = Path(directory) / f"workflow-{index}.yml"
                path.write_text(text)
                check_workflow_pins.check_file(path, pins, problems)
        return problems

    def test_sha_pin_with_version_comment_passes(self):
        problems = self.check(
            "jobs:\n  test:\n    runs-on: ubuntu-24.04\n    steps:\n"
            f"    - uses: actions/checkout@{SHA} # v7.0.1\n"
            "    - uses: ./.github/workflows/build.yml\n"
        )
        self.assertEqual(problems, [])

    def test_tag_and_branch_references_fail(self):
        problems = self.check(
            "steps:\n"
            "    - uses: actions/checkout@v5\n"
            "    - uses: pypa/gh-action-pypi-publish@release/v1\n"
        )
        self.assertEqual(len(problems), 2)
        self.assertIn("not pinned to a full commit SHA", problems[0])

    def test_sha_without_version_comment_fails(self):
        problems = self.check(f"steps:\n    - uses: actions/checkout@{SHA}\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("no version comment", problems[0])

    def test_same_action_pinned_two_ways_fails(self):
        problems = self.check(
            f"steps:\n    - uses: actions/checkout@{SHA} # v7.0.1\n",
            f"steps:\n    - uses: actions/checkout@{OTHER_SHA} # v6.0.2\n",
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("another workflow pins it", problems[0])

    def test_latest_runner_label_fails(self):
        problems = self.check("jobs:\n  test:\n    runs-on: ubuntu-latest\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_floating_reference_with_plain_comment_fails(self):
        problems = self.check(
            "steps:\n    - uses: actions/checkout@v5 # checkout source\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned to a full commit SHA", problems[0])

    def test_sha_with_malformed_version_comment_fails(self):
        problems = self.check(f"steps:\n    - uses: actions/checkout@{SHA} # main\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("no version comment", problems[0])

    def test_latest_runner_in_block_sequence_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    runs-on:\n      - self-hosted\n      - ubuntu-latest\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_latest_runner_in_matrix_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            "        os: [ubuntu-24.04, macos-latest]\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_latest_runner_in_matrix_block_list_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            "        os:\n          - windows-latest\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_latest_label_outside_runner_matrix_field_passes(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            "        fixture: [ubuntu-latest, windows-latest]\n"
            "    runs-on: ubuntu-24.04\n"
            "    steps:\n"
            '      - run: python test_labels.py "${{ matrix.fixture }}"\n'
        )
        self.assertEqual(problems, [])

    def test_latest_runner_in_matrix_include_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n      matrix:\n"
            "        include:\n"
            "          - os: ubuntu-latest\n"
            "            fixture: windows-latest\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_runner_matrix_field_is_scoped_to_its_job(self):
        problems = self.check(
            "jobs:\n"
            "  build:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os: [ubuntu-24.04]\n"
            "    runs-on: ${{ matrix.os }}\n"
            "  fixtures:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os: [ubuntu-latest]\n"
            "    runs-on: ubuntu-24.04\n"
        )
        self.assertEqual(problems, [])

    def test_floating_runner_in_own_job_matrix_still_fails(self):
        problems = self.check(
            "jobs:\n"
            "  fixtures:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os: [ubuntu-latest]\n"
            "    runs-on: ubuntu-24.04\n"
            "  build:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os: [macos-latest]\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("macos-latest", problems[0])

    def test_block_scalar_contents_are_not_workflow_keys(self):
        problems = self.check(
            "jobs:\n"
            "  test:\n"
            "    runs-on: ubuntu-24.04\n"
            "    steps:\n"
            "      - run: |\n"
            "          cat > fixture.yml <<'EOF'\n"
            "          uses: actions/checkout@v5\n"
            "          runs-on: ubuntu-latest\n"
            "          EOF\n"
            f"      - uses: actions/checkout@{SHA} # v7.0.1\n"
        )
        self.assertEqual(problems, [])

    def test_floating_reference_after_block_scalar_still_fails(self):
        problems = self.check(
            "jobs:\n"
            "  test:\n"
            "    runs-on: ubuntu-24.04\n"
            "    steps:\n"
            "      - run: >-\n"
            "          echo fixture\n"
            "      - uses: actions/checkout@v5\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned to a full commit SHA", problems[0])

    def test_flow_matrix_checks_only_runner_fields(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n"
            "      matrix: {os: [ubuntu-24.04], fixture: [ubuntu-latest]}\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(problems, [])

    def test_flow_matrix_floating_runner_still_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n"
            "      matrix: {fixture: [ubuntu-24.04], os: [macos-latest]}\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("macos-latest", problems[0])

    def test_flow_style_uses_floating_reference_fails(self):
        problems = self.check(
            "steps:\n    - { uses: actions/checkout@v5 }\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned to a full commit SHA", problems[0])

    def test_apostrophe_in_plain_scalar_hides_no_action(self):
        problems = self.check(
            "steps:\n"
            "    - { name: Check it's out, uses: actions/checkout@v5 }\n"
            "    - { name: Check runner's image,"
            " uses: actions/checkout@v5 }\n"
        )
        self.assertEqual(len(problems), 2)
        for problem in problems:
            self.assertIn("not pinned to a full commit SHA", problem)

    def test_apostrophe_in_plain_scalar_with_sha_pin_passes(self):
        problems = self.check(
            "steps:\n"
            f"    - {{ name: Check it's out,"
            f" uses: actions/checkout@{SHA} }} # v7.0.1\n"
        )
        self.assertEqual(problems, [])

    def test_flow_style_uses_sha_pin_passes(self):
        problems = self.check(
            f"steps:\n    - {{ uses: actions/checkout@{SHA} }} # v7.0.1\n"
        )
        self.assertEqual(problems, [])

    def test_runner_label_comment_is_not_the_label(self):
        problems = self.check(
            "jobs:\n"
            "  scalar:\n"
            "    runs-on: ubuntu-24.04 # avoid ubuntu-latest\n"
            "  sequence:\n"
            "    runs-on:\n"
            "      - ubuntu-24.04 # avoid ubuntu-latest\n"
            "  matrix:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os: [ubuntu-24.04] # avoid ubuntu-latest\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(problems, [])

    def test_floating_runner_with_comment_still_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    runs-on: ubuntu-latest # pin soon\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_flow_matrix_with_trailing_comment_still_fails(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n"
            "      matrix: {os: [ubuntu-latest]} # runner choices\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("floats", problems[0])

    def test_flow_matrix_pin_with_trailing_comment_passes(self):
        problems = self.check(
            "jobs:\n  test:\n    strategy:\n"
            "      matrix: {os: [ubuntu-24.04]} # avoid ubuntu-latest\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(problems, [])

    def test_flow_style_run_quoting_a_uses_line_passes(self):
        problems = self.check(
            "jobs:\n  test:\n    runs-on: ubuntu-24.04\n    steps:\n"
            "      - { run: 'echo uses: actions/checkout@v5' }\n"
            f"      - {{ name: checkout, uses: actions/checkout@{SHA} }}"
            " # v7.0.1\n"
        )
        self.assertEqual(problems, [])

    def test_comment_ending_in_a_pipe_hides_no_action(self):
        problems = self.check(
            "jobs:\n  test:\n    runs-on: ubuntu-24.04\n    steps:\n"
            "    # Example: |\n"
            "      - uses: actions/checkout@v5\n"
        )
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned to a full commit SHA", problems[0])

    def test_block_scalar_runner_labels_fail(self):
        problems = self.check(
            "jobs:\n"
            "  sequence:\n"
            "    runs-on:\n"
            "      - >-\n"
            "        ubuntu-latest\n"
            "  scalar:\n"
            "    runs-on: >-\n"
            "      windows-latest\n"
            "  matrix:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        os:\n"
            "          - >-\n"
            "            macos-latest\n"
            "    runs-on: ${{ matrix.os }}\n"
        )
        self.assertEqual(len(problems), 3)

    def test_block_scalar_values_outside_the_runner_pass(self):
        problems = self.check(
            "jobs:\n  test:\n"
            "    strategy:\n"
            "      matrix:\n"
            "        fixture: >-\n"
            "          ubuntu-latest\n"
            "    runs-on: >-\n"
            "      ubuntu-24.04\n"
            "    steps:\n"
            "      - run: |\n"
            "          echo ubuntu-latest\n"
        )
        self.assertEqual(problems, [])

    def test_quoted_sha_pin_with_version_comment_passes(self):
        problems = self.check(
            f'steps:\n    - uses: "actions/checkout@{SHA}" # v7.0.1\n'
        )
        self.assertEqual(problems, [])

    def test_docker_action_needs_a_digest(self):
        problems = self.check("steps:\n    - uses: docker://alpine:3.20\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned by digest", problems[0])


if __name__ == "__main__":
    unittest.main()
