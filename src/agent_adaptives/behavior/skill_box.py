"""Skill storage, versioning, and promotion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from agent_adaptives.common.schemas import Skill

try:
    import yaml  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    yaml = None


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or "skill"


def _parse_version(version: str) -> tuple[int, int, int]:
    m = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)\s*$", version or "0.0.0")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _bump_patch(version: str) -> str:
    major, minor, patch = _parse_version(version)
    return f"{major}.{minor}.{patch + 1}"


class SkillBox:
    """Manage approved skill artifacts on disk."""

    def __init__(self, root: str | Path = "skills") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _skill_dir(self, name: str) -> Path:
        return self.root / _slugify(name)

    def list_skill_names(self) -> list[str]:
        """List directory names that contain at least one loadable skill artifact."""
        if not self.root.exists():
            return []
        names: list[str] = []
        for p in sorted(self.root.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            if self.load(p.name) is not None:
                names.append(p.name)
        return names

    def list_skills(self) -> list[Path]:
        """List latest skill artifact files for each loadable skill directory."""
        paths: list[Path] = []
        for name in self.list_skill_names():
            latest = self.get_latest_path(name)
            if latest is not None:
                paths.append(latest)
        return paths

    def get_latest_path(self, name: str) -> Path | None:
        d = self._skill_dir(name)
        if not d.exists():
            return None
        files = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml", ".md"}]
        if not files:
            return None
        # Prefer highest parsed version in filename `vX.Y.Z.*`, else newest mtime.
        def key(p: Path):
            m = re.search(r"v(\d+\.\d+\.\d+)", p.stem)
            ver = _parse_version(m.group(1)) if m else (-1, -1, -1)
            return (ver, p.stat().st_mtime)
        return sorted(files, key=key)[-1]

    def load(self, name: str, version: str | None = None) -> Skill | None:
        path = self.get_path(name, version=version)
        if path is None or not path.exists():
            return None
        try:
            return self._load_file(path)
        except Exception:
            # Fallback: try any readable artifact in the skill directory.
            d = self._skill_dir(name)
            candidates = [p for p in d.iterdir() if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml", ".md"}]
            for cand in sorted(candidates, key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    return self._load_file(cand)
                except Exception:
                    continue
            return None

    def get_path(self, name: str, version: str | None = None) -> Path | None:
        d = self._skill_dir(name)
        if not d.exists():
            return None
        if version is None:
            return self.get_latest_path(name)
        for ext in (".json", ".yaml", ".yml", ".md"):
            p = d / f"v{version}{ext}"
            if p.exists():
                return p
        return None

    def next_version(self, name: str) -> str:
        latest = self.load(name)
        if latest is None:
            return "1.0.0"
        return _bump_patch(latest.version)

    def save(self, skill: Skill, *, promote: bool = True, format: str = "json") -> Path:
        """Persist a skill as a versioned artifact; optionally bump if version exists."""
        if not skill.approved and promote:
            raise ValueError("Cannot promote an unapproved skill")

        d = self._skill_dir(skill.name)
        d.mkdir(parents=True, exist_ok=True)

        # Avoid overwriting existing version files by bumping patch.
        if self.get_path(skill.name, skill.version) is not None:
            skill.version = self.next_version(skill.name)

        fmt = format.lower().lstrip(".")
        path = d / f"v{skill.version}.{ 'yml' if fmt == 'yaml' else ('md' if fmt == 'md' else 'json') }"
        if fmt == "json":
            self._write_json(path, skill)
        elif fmt in {"yaml", "yml"}:
            self._write_yaml(path, skill)
        elif fmt == "md":
            self._write_markdown(path, skill)
        else:
            raise ValueError(f"Unsupported skill format: {format}")
        return path

    def promote(self, skill: Skill, *, format: str = "json") -> Path:
        skill.approved = True
        return self.save(skill, promote=True, format=format)

    def as_context(self, names: list[str] | None = None) -> str:
        """Render promoted skills as prompt/context text."""
        selected = names or self.list_skill_names()
        chunks: list[str] = []
        for name in selected:
            skill = self.load(name)
            if skill is None or not skill.approved:
                continue
            chunks.append(self._to_markdown(skill))
        return "\n\n".join(chunks).strip()

    def _skill_to_dict(self, skill: Skill) -> dict[str, Any]:
        return skill.to_dict() if hasattr(skill, "to_dict") else skill.model_dump(mode="json")  # type: ignore[attr-defined]

    def _write_json(self, path: Path, skill: Skill) -> None:
        path.write_text(json.dumps(self._skill_to_dict(skill), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def _write_yaml(self, path: Path, skill: Skill) -> None:
        if yaml is None:
            # Fallback to JSON content if PyYAML is unavailable.
            self._write_json(path.with_suffix(".json"), skill)
            return
        path.write_text(yaml.safe_dump(self._skill_to_dict(skill), sort_keys=False), encoding="utf-8")

    def _write_markdown(self, path: Path, skill: Skill) -> None:
        path.write_text(self._to_markdown(skill) + "\n", encoding="utf-8")

    def _to_markdown(self, skill: Skill) -> str:
        lines = [f"# {skill.name} (v{skill.version})", "", skill.description]
        if skill.trigger:
            lines += ["", f"**Trigger:** {skill.trigger}"]
        if skill.steps:
            lines += ["", "## Steps", *[f"- {s}" for s in skill.steps]]
        if skill.guardrails:
            lines += ["", "## Guardrails", *[f"- {g}" for g in skill.guardrails]]
        if skill.approved_reason:
            lines += ["", f"**Approved reason:** {skill.approved_reason}"]
        return "\n".join(lines).strip()

    def _load_file(self, path: Path) -> Skill:
        suffix = path.suffix.lower()
        if suffix == ".json":
            data = json.loads(path.read_text(encoding="utf-8"))
        elif suffix in {".yaml", ".yml"} and yaml is not None:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        elif suffix == ".md":
            data = self._parse_markdown(path.read_text(encoding="utf-8"), path)
        else:
            # Try JSON as a fallback.
            data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid skill artifact: {path}")
        return Skill.from_dict(data) if hasattr(Skill, "from_dict") else Skill.model_validate(data)  # type: ignore[attr-defined]

    def _parse_markdown(self, text: str, path: Path) -> dict[str, Any]:
        lines = [ln.rstrip() for ln in text.splitlines()]
        name = path.parent.name
        version = "1.0.0"
        if lines and lines[0].startswith("# "):
            m = re.match(r"#\s+(.*?)\s+\(v([^\)]+)\)", lines[0])
            if m:
                name, version = m.group(1).strip(), m.group(2).strip()
            else:
                name = lines[0][2:].strip() or name
        desc_lines: list[str] = []
        steps: list[str] = []
        guardrails: list[str] = []
        trigger = None
        section = "desc"
        for ln in lines[1:]:
            s = ln.strip()
            if s.lower().startswith("**trigger:**"):
                trigger = s.split(":", 1)[1].strip() or None
                section = "meta"
                continue
            if s == "## Steps":
                section = "steps"
                continue
            if s == "## Guardrails":
                section = "guardrails"
                continue
            if s.startswith("## "):
                section = "meta"
                continue
            if s.startswith("- ") and section in {"steps", "guardrails"}:
                (steps if section == "steps" else guardrails).append(s[2:].strip())
                continue
            if section == "desc" and s and not s.startswith("**Approved reason:**"):
                desc_lines.append(s)
        return {
            "name": name,
            "version": version,
            "description": " ".join(desc_lines).strip(),
            "trigger": trigger,
            "steps": steps,
            "guardrails": guardrails,
            "approved": True,
        }
