"""Configuration precedence for local app restarts."""

from pathlib import Path
import runpy

import config


def test_project_dotenv_overrides_inherited_configuration(tmp_path, monkeypatch):
    project = tmp_path / "project"
    source = project / "backend" / "src" / "config.py"
    source.parent.mkdir(parents=True)
    source.write_text(Path(config.__file__).read_text())
    (project / ".env").write_text(
        "LLM_PROVIDER=openrouter\n"
        "OPENROUTER_MODEL=anthropic/claude-sonnet-5.5\n"
    )
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OPENROUTER_MODEL", "openrouter/auto")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "37")
    monkeypatch.chdir(tmp_path)

    loaded = runpy.run_path(str(source))

    assert loaded["LLM_PROVIDER_NAME"] == "openrouter"
    assert loaded["_get_str"]("OPENROUTER_MODEL", "") == "anthropic/claude-sonnet-5.5"
    assert loaded["LLM_TIMEOUT_SECONDS"] == 37
