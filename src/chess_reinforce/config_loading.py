import copy
import shutil
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

STRICT = ConfigDict(frozen=True, extra="forbid")  # unknown keys are errors: a typo must not silently keep a default


class ConfigOverrideError(ValueError):
    pass


def parse_value(text: str) -> Any:
    """Read an override value with TOML's rules (3e-4 -> float, true -> bool); anything else stays a string."""
    try:
        return tomllib.loads(f"value = {text}")["value"]
    except tomllib.TOMLDecodeError:
        return text


def apply_overrides(data: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply 'section.key=value' overrides to the raw TOML data. Unknown keys are left for pydantic to reject."""
    result = copy.deepcopy(data)
    for override in overrides:
        path, sep, text = override.partition("=")
        if not sep or not path:
            raise ConfigOverrideError(f"Expected KEY=VALUE, got {override!r}")
        *sections, key = path.strip().split(".")
        node = result
        for section in sections:
            node = node.setdefault(section, {})
            if not isinstance(node, dict):
                raise ConfigOverrideError(f"{section!r} in {path!r} is a value, not a section")
        node[key] = parse_value(text.strip())
    return result


def load_toml_config[C: BaseModel](model: type[C], path: Path, overrides: Sequence[str] = ()) -> C:
    with path.open("rb") as file:
        data = tomllib.load(file)
    return model.model_validate(apply_overrides(data, overrides))


def save_run_config(config: BaseModel, source: Path, run_dir: Path) -> None:
    shutil.copyfile(source, run_dir / "config.toml")  # as written, with its comments
    (run_dir / "config.resolved.json").write_text(config.model_dump_json(indent=2))  # defaults and --set overrides applied
