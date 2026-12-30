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

    def test_docker_action_needs_a_digest(self):
        problems = self.check("steps:\n    - uses: docker://alpine:3.20\n")
        self.assertEqual(len(problems), 1)
        self.assertIn("not pinned by digest", problems[0])


if __name__ == "__main__":
    unittest.main()
