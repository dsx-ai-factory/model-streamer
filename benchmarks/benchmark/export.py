# SPDX-FileCopyrightText: Copyright (c) 2026 Sriniketh J
# SPDX-License-Identifier: Apache-2.0
"""Write ranked sweep points as JSON or CSV."""
import csv
import json
import time


CSV_FIELDS = ("gibps", "min", "max", "load_s", "cpu_s_per_gib", "peak_rss_gib", "fs_strategy", "ok", "error")


def write_json(rows, path, meta):
    """Write a sweep summary with its model and test metadata."""
    out = {"schema": 1, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "model": meta["model"], "test": meta["test"], "points": rows}
    with open(path, "w") as f:
        json.dump(out, f, indent=2)


def _csv_value(value):
    if value is None:
        return ""
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value)
    return value


def _csv_setting_columns(setting_keys, reserved):
    """Map setting names to unique CSV columns outside reserved fields."""
    used = set(reserved)
    setting_columns = {}
    for key in setting_keys:
        name = f"env_{key}" if key in reserved else key
        while name in used:
            name = "_" + name
        setting_columns[key] = name
        used.add(name)
    return setting_columns


def write_csv(rows, path):
    """Write sweep settings and measurements, quoting values with the csv module."""
    setting_keys = list(dict.fromkeys(key for row in rows for key in row.get("settings", {})))
    reserved = {"rank", *CSV_FIELDS}
    setting_columns = _csv_setting_columns(setting_keys, reserved)
    fields = ["rank", *[setting_columns[key] for key in setting_keys], *CSV_FIELDS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {setting_columns[key]: _csv_value(row.get("settings", {}).get(key))
                      for key in setting_keys}
            values.update({key: _csv_value(row.get(key)) for key in ("rank", *CSV_FIELDS)})
            writer.writerow(values)
