"""Memory-fabric session identity seam (MFP-019/020): ``_memory_provider_init_kwargs``
relays the session's gateway identity as ``session_tags`` so the fail-closed fabric
plugin can grade it at ``provider.initialize``.

Law: identity is DECLARED by the harness, never minted. grade=verified only when
the gateway actually supplied chat+thread; a session without channel identity
gets NO session_tags (stays UNSCOPED by design) until the scheduler identity
seam lands. A cwd that is a git work tree contributes its declared project name
(the repo root basename, never the home dir itself).
"""

from types import SimpleNamespace

import pytest

from agent.agent_init import _GATEWAY_IDENTITY_PARAMS, _memory_provider_init_kwargs


def _fake_agent(**identity):
    """The attribute surface ``_memory_provider_init_kwargs`` reads."""
    base = {f"_{name}": None for name in _GATEWAY_IDENTITY_PARAMS}
    base.update({f"_{k}": v for k, v in identity.items()})
    return SimpleNamespace(
        session_id="sess-fabric", _session_db=None, _emit_warning=None,
        _emit_status=None, session_cwd=None, **base,
    )


def test_gateway_session_gets_verified_session_tags():
    kw = _memory_provider_init_kwargs(
        _fake_agent(chat_id="-1003310984808", thread_id="9652"), "telegram")
    tags = kw.get("session_tags")
    assert tags is not None, "gateway chat identity must be relayed as session_tags"
    assert tags["grade"] == "verified"
    assert tags["chat_id"] == "-1003310984808"
    assert tags["thread_id"] == "9652"


def test_session_without_channel_identity_gets_no_tags():
    kw = _memory_provider_init_kwargs(_fake_agent(), "telegram")
    assert kw.get("session_tags") is None, (
        "no gateway identity -> no tags: the fail-closed fabric must keep this "
        "session UNSCOPED (identity is never minted from the session id)")


def test_partial_identity_gets_no_tags():
    kw = _memory_provider_init_kwargs(_fake_agent(chat_id="123"), "telegram")
    assert kw.get("session_tags") is None, "chat without thread is incomplete: no tags"


def test_git_repo_cwd_declares_project(tmp_path, monkeypatch):
    import subprocess
    repo = tmp_path / "hermes-canopy"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    agent = _fake_agent(chat_id="c", thread_id="t")
    agent.session_cwd = str(repo)
    kw = _memory_provider_init_kwargs(agent, "telegram")
    assert kw["session_tags"]["project"] == "hermes-canopy"


def test_home_cwd_declares_no_project(tmp_path):
    agent = _fake_agent(chat_id="c", thread_id="t")
    agent.session_cwd = str(tmp_path)  # not a git repo -> no project tag
    kw = _memory_provider_init_kwargs(agent, "telegram")
    assert "project" not in kw.get("session_tags", {})
