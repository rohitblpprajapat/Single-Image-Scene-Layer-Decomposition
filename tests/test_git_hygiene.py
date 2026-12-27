"""Verify .gitignore excludes all agent files, secrets, caches, weights, and outputs."""

from __future__ import annotations

from pathlib import Path


def test_gitignore_contains_required_exclusions() -> None:
    gitignore = Path(".gitignore").read_text(encoding="utf-8")
    required_patterns = [
        ".gemini/",
        ".claude/",
        ".codex/",
        ".cursor/",
        ".agent/",
        ".agents/",
        "CLAUDE.md",
        "GEMINI.md",
        "AGENTS.md",
        ".env",
        "*.local.json",
        "outputs/",
        "weights/",
        ".venv/",
    ]
    for pattern in required_patterns:
        assert pattern in gitignore, f"Missing required .gitignore pattern: {pattern}"
