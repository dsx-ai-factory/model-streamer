# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""The settings a sweep runs: every combination of the --vary values, each with the fixed --env settings.

A value is taken whole, as bench.py takes an --env value, so it may hold commas and "=" (FS_QUEUE_DEPTH="64,nfs=32").
That is why a key is repeated to add values rather than listing them in one argument.
"""
import itertools
import re

MAX_POINTS = 64
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")


class GridError(ValueError):
    pass


def split(option, kv):
    key, sep, value = kv.partition("=")
    if not sep:
        raise GridError(f"{option} {kv}: expected KEY=VALUE")
    if not key:
        raise GridError(f"{option} {kv}: empty key")
    if not NAME.match(key):
        raise GridError(f"{option} {kv}: {key!r} is not a valid environment variable name")
    if not value:
        raise GridError(f"{option} {kv}: empty value")
    if "\n" in value or "\r" in value:
        # --dry-run prints one line per point.
        raise GridError(f"{option} {key}: the value holds a line break")
    return key, value


def parse_vary(items):
    """{key: [values]} in the order the keys and values were first given."""
    vary = {}
    for kv in items:
        key, value = split("--vary", kv)
        values = vary.setdefault(key, [])
        if value in values:
            raise GridError(f"--vary {kv}: {key} is given this value twice")
        values.append(value)
    return vary


def parse_env(items):
    """{key: value} for the settings every point shares; a later --env for a key wins, as in bench.py."""
    return dict(split("--env", kv) for kv in items)


def expand(vary, env=None, max_points=MAX_POINTS):
    """Every point as {key: value}: the fixed settings, then one value of each varied key. The first varied key
    changes slowest, and each key's values keep the order they were given in."""
    env = env or {}
    both = [key for key in vary if key in env]
    if both:
        raise GridError(f"{', '.join(both)} given in both --vary and --env")
    count = 1
    for values in vary.values():
        count *= len(values)
    if count > max_points:
        raise GridError(f"{count} points is more than {max_points}; raise the limit with --max-points")
    keys = list(vary)
    return [dict(env, **dict(zip(keys, combo))) for combo in itertools.product(*(vary[k] for k in keys))]
