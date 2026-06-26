"""Turn a unified diff into a list of review sub-tasks.

A PR is not one task — it's a bundle of review work of very different difficulty.
Summarizing the change is trivial; spotting a security bug in an auth-token path is
hard. We decompose the diff into sub-tasks and attach the diff-derived *signals* that
Minima classifies over (task_type + difficulty -> cluster).

Pure stdlib, fully deterministic.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Paths that make a change security-sensitive. A hit here pushes difficulty up.
SENSITIVE_RE = re.compile(r"(auth|token|secret|password|passwd|crypto|payment|jwt|session)", re.I)

# Added-line keywords used as a cheap proxy for logical complexity.
CONTROL_FLOW_RE = re.compile(r"\b(if|for|while|try|except|elif|and|or|return|raise)\b")


@dataclass
class ReviewTask:
    """One unit of review work, tagged with the signals Minima reasons over."""

    kind: str            # summary | style | tests | logic | security | architecture
    task_type: str       # docs | code
    difficulty: str      # easy | medium | hard
    description: str
    target_files: list[str]
    signals: dict = field(default_factory=dict)

    @property
    def cluster(self) -> str:
        """The task cluster Minima keys memory and priors on, e.g. 'code:hard'."""
        return f"{self.task_type}:{self.difficulty}"


@dataclass
class FileChange:
    path: str
    added: int
    removed: int
    added_text: str


def _parse_diff(diff_text: str) -> list[FileChange]:
    """Split a unified diff into per-file change records (stdlib only)."""
    changes: list[FileChange] = []
    # Each file section starts with `diff --git a/... b/...`.
    sections = re.split(r"^diff --git ", diff_text, flags=re.M)
    for section in sections:
        section = section.strip()
        if not section:
            continue
        # Recover the path from the `a/<path> b/<path>` header line.
        header = section.splitlines()[0]
        m = re.search(r"a/(\S+)\s+b/(\S+)", header)
        path = m.group(2) if m else header.split()[-1]

        added = removed = 0
        added_lines: list[str] = []
        for line in section.splitlines()[1:]:
            if line.startswith("+++") or line.startswith("---"):
                continue
            if line.startswith("+"):
                added += 1
                added_lines.append(line[1:])
            elif line.startswith("-"):
                removed += 1
        changes.append(
            FileChange(path=path, added=added, removed=removed, added_text="\n".join(added_lines))
        )
    return changes


def _signals(changes: list[FileChange]) -> dict:
    added_text = "\n".join(c.added_text for c in changes)
    return {
        "lines_changed": sum(c.added + c.removed for c in changes),
        "files_touched": len(changes),
        "sensitive_path": any(SENSITIVE_RE.search(c.path) for c in changes)
        or bool(SENSITIVE_RE.search(added_text)),
        "complexity": len(CONTROL_FLOW_RE.findall(added_text)),
    }


def decompose(diff_text: str) -> list[ReviewTask]:
    """Decompose a unified diff into review sub-tasks with diff-derived signals."""
    changes = _parse_diff(diff_text)
    sig = _signals(changes)
    files = [c.path for c in changes]

    has_code = any(not c.path.lower().endswith((".md", ".rst", ".txt")) for c in changes)
    code_files = [c.path for c in changes if not c.path.lower().endswith((".md", ".rst", ".txt"))]

    tasks: list[ReviewTask] = []

    # 1) Summary — always present, always trivial.
    tasks.append(
        ReviewTask(
            kind="summary",
            task_type="code" if has_code else "docs",
            difficulty="easy",
            description="Summarize what this PR changes.",
            target_files=files,
            signals=sig,
        )
    )

    # 2) Style / conventions — trivial.
    tasks.append(
        ReviewTask(
            kind="style",
            task_type="code" if has_code else "docs",
            difficulty="easy",
            description="Check naming, formatting and convention compliance.",
            target_files=files,
            signals=sig,
        )
    )

    if has_code:
        # 3) Tests — moderate.
        tasks.append(
            ReviewTask(
                kind="tests",
                task_type="code",
                difficulty="medium",
                description="Assess test coverage for the changed code.",
                target_files=code_files,
                signals=sig,
            )
        )

        # 4) Logic review — medium normally, hard when the change is complex or sensitive.
        logic_hard = sig["sensitive_path"] or sig["complexity"] >= 6
        tasks.append(
            ReviewTask(
                kind="logic",
                task_type="code",
                difficulty="hard" if logic_hard else "medium",
                description="Find logic errors and incorrect control flow.",
                target_files=code_files,
                signals=sig,
            )
        )

        # 5) Security — only when the change touches a sensitive path. Always hard.
        if sig["sensitive_path"]:
            tasks.append(
                ReviewTask(
                    kind="security",
                    task_type="code",
                    difficulty="hard",
                    description="Audit for security vulnerabilities in the changed paths.",
                    target_files=code_files,
                    signals=sig,
                )
            )

        # 6) Architecture — only for broad changes. Hard.
        if sig["files_touched"] >= 3:
            tasks.append(
                ReviewTask(
                    kind="architecture",
                    task_type="code",
                    difficulty="hard",
                    description="Evaluate design and architectural trade-offs.",
                    target_files=code_files,
                    signals=sig,
                )
            )

    return tasks
