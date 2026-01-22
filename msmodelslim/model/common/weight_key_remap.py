# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2025 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

"""
Utilities for remapping weight keys (tensor names) using ordered glob-style rules.

This is intended for post-processing exported artifacts (e.g. AscendV1 saver)
to match downstream runtimes' expected naming conventions (e.g. vLLM mappers).

Rule format
-----------
- Rules are applied in order; the first matching rule is used.
- Patterns use glob syntax: `*` and `?` are supported.
- Replacement strings can reference the whole match and captured wildcards:
  - `{0}`: the whole matched string
  - `{1}`, `{2}`, ...: wildcard groups in the pattern, in order of appearance

Examples
--------
1) Add a prefix for all keys:
    rules = [("*", "thinker.{0}")]

2) Prefix only LLM weights but leave metadata keys unchanged (caller filters):
    rules = [("model.*", "thinker.model.{1}")]

3) Rename subtrees:
    rules = [("visual.blocks.*.attn.qkv.*", "vision_encoder.blocks.{1}.attn.qkv.{2}")]
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class KeyRemapRule:
    pattern: str
    replacement: str
    _regex: re.Pattern
    _num_groups: int


def _compile_glob_with_groups(pattern: str) -> tuple[re.Pattern, int]:
    """
    Compile a glob pattern to regex with capturing groups for '*' and '?'.
    """
    regex = ["^"]
    num_groups = 0
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c == "*":
            # Treat consecutive '*' as a single greedy capture.
            while i + 1 < len(pattern) and pattern[i + 1] == "*":
                i += 1
            num_groups += 1
            regex.append("(.*)")
        elif c == "?":
            num_groups += 1
            regex.append("(.)")
        else:
            regex.append(re.escape(c))
        i += 1
    regex.append("$")
    return re.compile("".join(regex)), num_groups


def build_key_remap_rules(
    mapping: Mapping[str, str] | Sequence[tuple[str, str]],
) -> list[KeyRemapRule]:
    """
    Build ordered remap rules from a mapping or a list of (pattern, replacement).
    """
    items: Sequence[tuple[str, str]]
    if isinstance(mapping, Mapping):
        # dict preserves insertion order in Python 3.7+
        items = list(mapping.items())
    else:
        items = list(mapping)

    rules: list[KeyRemapRule] = []
    for pat, rep in items:
        regex, n = _compile_glob_with_groups(pat)
        rules.append(KeyRemapRule(pattern=pat, replacement=rep, _regex=regex, _num_groups=n))
    return rules


def remap_key(key: str, rules: Sequence[KeyRemapRule]) -> str:
    """
    Remap a single key using the first matching rule.
    If no rule matches, returns the original key.
    """
    for rule in rules:
        m = rule._regex.match(key)
        if not m:
            continue
        # groups() are wildcard captures in order; {0} is whole match.
        parts = (m.group(0), *m.groups())
        try:
            return rule.replacement.format(*parts)
        except Exception:
            # If formatting fails, fall back to original key to avoid corruption.
            return key
    return key


def remap_keys(
    keys: Iterable[str],
    rules: Sequence[KeyRemapRule],
) -> dict[str, str]:
    """
    Return a dict mapping old_key -> new_key for provided keys.
    """
    out: dict[str, str] = {}
    for k in keys:
        out[k] = remap_key(k, rules)
    return out
