"""A persisted (provider, model) route must be validated against the provider's DECLARED model list
at resume, and a dead pair dropped to the ambient chain (2026-12-13 wake storm).

A nested ``gateway_runtime`` route wins whole at resume, and the provider catalogue changed under
it (Ollama Cloud renamed/removed six ids overnight): ~130 lane sessions woke, dispatched the dead
pair, and ground 403/404 storms for hours. The judge is the provider's DECLARED configuration
model list ONLY — pure, cached-config read, no network call, no meaningful latency on the resume
path (a cached live-catalogue refresh may be designed for the future but never runs inline).

Policies pinned here: a pair absent from its provider's declared list drops the whole route (model
and provider), so the session resumes on the ambient model chain; a pair the list names is kept
untouched; a provider that declares NO list is UNVALIDATED and its pair is kept (a list-less
provider — minimax, commandcode, 9router, a dormant xkiro that will return — is not evidence of a
dead pair). Both resume readers share the seam: the session-resume machinery
(``_stored_session_runtime_overrides``) and CLI ``--resume`` (``stored_session_route``).
"""

import json

import pytest

from hermes_cli.cli_model_switch_mixin import stored_session_route
from persistence.gateway.routing import (
    RESUME_PAIR_DECLARED_INVALID,
    RESUME_PAIR_DECLARED_UNVALIDATED,
    RESUME_PAIR_DECLARED_VALID,
    declared_route_verdict,
)
from tui_gateway import server as tui_server
from tui_gateway.server import _stored_session_runtime_overrides

OLLAMA_DECLARED = ["hy4", "glm-5.3-flash", "kimi-k3", "deepseek-v4.1-flash:1017", "muse-spark-open"]
SYNTHETIC_DECLARED = ["hf:zai-org/GLM-5.3-Flash", "hf:moonshotai/Kimi-K3"]


def _gateway_runtime_row(provider, model, base_url=None):
    return {"model": "gpt-6.1-terra", "billing_provider": "custom",
            "billing_base_url": base_url or "",
            "title": "lane session",
            "model_config": json.dumps({"gateway_runtime": {
                "provider": provider, "base_url": base_url, "api_mode": "chat_completions",
                "model": model, "fallback_active": True}})}


@pytest.fixture
def declared_lookup(monkeypatch):
    """The declared-list resolver, pinned to explicit catalogues; everything else is no list."""
    def _resolve(provider, base_url=None, model=None, *, config=None):
        catalogues = {"ollama-cloud": OLLAMA_DECLARED, "synthetic": SYNTHETIC_DECLARED}
        return catalogues.get(str(provider or "").strip())
    monkeypatch.setattr("hermes_cli.runtime_provider_custom.declared_provider_models", _resolve)
    # Keep the routable-provider heal out of these units: the seam under test is the declared pair.
    monkeypatch.setattr(tui_server, "_is_routable_provider", lambda provider: True)
    return _resolve


# ---------------------------------------------------------------------------
# FIX 1: the session-resume machinery reader
# ---------------------------------------------------------------------------


def test_resume_drops_pair_missing_from_declared_models(declared_lookup):
    """The exact storm shape: ollama-cloud + tencent/hy4-preview, a six-id pair in no config list."""
    overrides = _stored_session_runtime_overrides(
        _gateway_runtime_row("ollama-cloud", "tencent/hy4-preview", "https://ollama.com/v1"))
    assert overrides == {}


def test_resume_drops_whole_renamed_pair(declared_lookup):
    """deepseek-flash was renamed deepseek-v4.1-flash upstream: the old id must not run on the
    ambient provider either — the whole route drops, not just the provider half."""
    assert _stored_session_runtime_overrides(
        _gateway_runtime_row("ollama-cloud", "deepseek-flash", "https://ollama.com/v1")) == {}


def test_resume_keeps_valid_declared_pair(declared_lookup):
    """A pair the provider's declared list still names resumes exactly as stored."""
    overrides = _stored_session_runtime_overrides(
        _gateway_runtime_row("synthetic", "hf:zai-org/GLM-5.3-Flash", "https://api.synthetic.new/v1"))
    assert overrides["model_override"] == {
        "model": "hf:zai-org/GLM-5.3-Flash", "provider": "synthetic",
        "base_url": "https://api.synthetic.new/v1", "api_mode": "chat_completions"}
    assert overrides["provider_override"] == "synthetic"


def test_resume_keeps_pair_and_session_preferences_when_pair_is_valid(declared_lookup):
    """Session-level preferences ride along a valid route untouched."""
    row = _gateway_runtime_row("synthetic", "hf:zai-org/GLM-5.3-Flash", "https://api.synthetic.new/v1")
    row["model_config"] = json.dumps({
        "gateway_runtime": {"provider": "synthetic", "base_url": "https://api.synthetic.new/v1",
                            "api_mode": "chat_completions", "model": "hf:zai-org/GLM-5.3-Flash"},
        "reasoning_config": {"effort": "high"}, "service_tier": "normal"})
    overrides = _stored_session_runtime_overrides(row)
    assert overrides["model_override"]["model"] == "hf:zai-org/GLM-5.3-Flash"
    assert overrides["reasoning_config_override"] == {"effort": "high"}
    assert overrides["service_tier_override"] == ""


def test_resume_keeps_pair_when_provider_declares_no_models(declared_lookup):
    """The xkiro family: a provider with no declared model list is UNVALIDATED, not invalid — its
    stored pair survives (xkiro is expected to return; list-less providers serve dynamic
    catalogues no config file enumerates)."""
    overrides = _stored_session_runtime_overrides(
        _gateway_runtime_row("custom:xkiro", "openai/gpt-6.1-sol", "https://api.xkiro.com/v1"))
    assert overrides["model_override"]["model"] == "openai/gpt-6.1-sol"
    assert overrides["provider_override"] == "custom:xkiro"


def test_resume_keeps_pair_for_unknown_provider(declared_lookup):
    """A provider the catalogue lookup cannot name at all is likewise unvalidated, not dropped."""
    overrides = _stored_session_runtime_overrides(
        _gateway_runtime_row("mystery-provider", "some-model", "https://mystery.example/v1"))
    assert overrides["model_override"]["provider"] == "mystery-provider"


def test_resume_keeps_plain_rows_without_a_route(declared_lookup):
    """No persisted route and no stored model: nothing to validate, nothing dropped."""
    row = {"title": "chat", "model_config": json.dumps({"_worktrees": {}})}
    assert _stored_session_runtime_overrides(row) == {}
    # A row whose only record is the billing model column keeps that model with no provider half.
    row = {"model": "gpt-6.1-terra", "title": "chat", "model_config": json.dumps({"_worktrees": {}})}
    overrides = _stored_session_runtime_overrides(row)
    assert overrides["model_override"] == {"model": "gpt-6.1-terra", "provider": None,
                                           "base_url": None, "api_mode": None}
    assert overrides.get("provider_override") is None


# ---------------------------------------------------------------------------
# FIX 1: the CLI --resume reader (same seam, same policy)
# ---------------------------------------------------------------------------


def test_cli_resume_drops_dead_pair_to_ambient(declared_lookup):
    row = _gateway_runtime_row("ollama-cloud", "openai/gpt-6.1-sol", "https://ollama.com/v1")
    assert stored_session_route(row, current_model="gpt-6.1-terra", current_provider="custom") is None


def test_cli_resume_keeps_valid_pair(declared_lookup):
    row = _gateway_runtime_row("synthetic", "hf:zai-org/GLM-5.3-Flash", "https://api.synthetic.new/v1")
    route = stored_session_route(row, current_model="gpt-6.1-terra", current_provider="custom")
    assert route == ("hf:zai-org/GLM-5.3-Flash", "synthetic", "https://api.synthetic.new/v1",
                     "chat_completions", True)


def test_cli_resume_keeps_list_less_provider_pair(declared_lookup):
    row = _gateway_runtime_row("custom:xkiro", "openai/gpt-6.1-terra", "https://api.xkiro.com/v1")
    route = stored_session_route(row, current_model="gpt-6.1-terra", current_provider="custom")
    assert route is not None and route[0] == "openai/gpt-6.1-terra"


# ---------------------------------------------------------------------------
# The pure judge and the config lookup
# ---------------------------------------------------------------------------


def test_declared_route_verdict_tri_state():
    assert declared_route_verdict("ollama-cloud", "hy4", OLLAMA_DECLARED) == RESUME_PAIR_DECLARED_VALID
    assert declared_route_verdict("ollama-cloud", "tencent/hy4-preview", OLLAMA_DECLARED) == RESUME_PAIR_DECLARED_INVALID
    assert declared_route_verdict("ollama-cloud", "hy4", None) == RESUME_PAIR_DECLARED_UNVALIDATED
    assert declared_route_verdict("ollama-cloud", "hy4", []) == RESUME_PAIR_DECLARED_UNVALIDATED
    assert declared_route_verdict("", "hy4", OLLAMA_DECLARED) == RESUME_PAIR_DECLARED_UNVALIDATED
    assert declared_route_verdict("ollama-cloud", "", OLLAMA_DECLARED) == RESUME_PAIR_DECLARED_UNVALIDATED
    assert declared_route_verdict(None, None, None) == RESUME_PAIR_DECLARED_UNVALIDATED


def test_declared_provider_models_resolves_route_identities():
    from hermes_cli.runtime_provider_custom import declared_provider_models
    config = {"providers": {
        "xkiro": {"api_key_env": "XKIRO_API_KEY", "base_url": "https://api.xkiro.com/v1"},
        "myrelay": {"base_url": "https://relay.example/v1", "models": ["m1", "m2"]},
        "ollama-cloud": {"base_url": "https://ollama.com/v1", "models": OLLAMA_DECLARED},
    }}
    # custom:<name> names the providers entry directly.
    assert declared_provider_models("custom:xkiro", "https://api.xkiro.com/v1", "sol", config=config) is None
    # Bare custom (the billing class named endpoints report) resolves via its endpoint.
    assert declared_provider_models("custom", "https://relay.example/v1", "m1", config=config) == ["m1", "m2"]
    # Plain key, case-normalized.
    assert declared_provider_models("OLLAMA-CLOUD", None, None, config=config) == OLLAMA_DECLARED
    # Unknown key and empty list both read as no declared list.
    assert declared_provider_models("ghost", None, None, config=config) is None
    assert declared_provider_models("myrelay", None, None,
                                    config={"providers": {"myrelay": {"models": []}}}) is None


def test_declared_provider_models_unions_sibling_entries_on_one_endpoint():
    """Same upstream API, different accounts: what ONE entry on the endpoint declares, the endpoint
    declares. deepseek-foreman omits ``deepseek-v4-flash`` while deepseek-payg (same
    api.deepseek.com URL) lists it — 900+ sessions served that pair through the foreman account, so
    the foreman route must NOT read as dead."""
    from hermes_cli.runtime_provider_custom import declared_provider_models
    config = {"providers": {
        "deepseek-foreman": {"api_key": "***", "base_url": "https://api.deepseek.com/v1",
                             "models": ["deepseek-flash", "deepseek-v4-pro"]},
        "deepseek-payg": {"api_key_env": "DEEPSEEK_PAYG_API_KEY", "base_url": "https://api.deepseek.com/v1",
                          "models": ["deepseek-v4-flash", "deepseek-v4-pro"]},
        "synthetic": {"base_url": "https://api.synthetic.new/v1", "models": ["hf:zai-org/GLM-5.3-Flash"]},
    }}
    declared = declared_provider_models("custom:deepseek-foreman", None, "deepseek-v4-flash", config=config)
    assert "deepseek-v4-flash" in declared and "deepseek-flash" in declared
    # A list-less primary inherits its endpoint's catalogue...
    config["providers"]["xkiro"] = {"api_key_env": "XKIRO_API_KEY", "base_url": "https://api.xkiro.com/v1"}
    config["providers"]["xkiro-2"] = {"api_key_env": "XKIRO_API_KEY_2", "base_url": "https://api.xkiro.com/v1",
                                      "models": ["openai/gpt-6.1-sol"]}
    assert declared_provider_models("custom:xkiro", "https://api.xkiro.com/v1", None, config=config) == \
        ["openai/gpt-6.1-sol"]
    # ...but another endpoint's catalogue says nothing about this one.
    assert declared_provider_models("synthetic", None, "deepseek-v4-flash", config=config) == ["hf:zai-org/GLM-5.3-Flash"]


def test_declared_provider_models_includes_config_declared_routes():
    """The fallback chain and the default pick declare exact routes outside any models list: a pair
    the configuration itself dispatches (``9router/cx/gpt-6.1-terra`` was a live chain hop with no
    9router models list) must not read as dead."""
    from hermes_cli.runtime_provider_custom import declared_provider_models
    config = {
        "providers": {"9router": {"api_key_env": "ROUTER9_API_KEY",
                                  "base_url": "http://100.99.183.108:20128/v1"}},
        "model": {"provider": "custom:cliproxy-canary", "default": "gpt-6.1-terra",
                  "fallback_providers": [
                      {"provider": "synthetic", "model": "hf:zai-org/GLM-5.3-Flash"},
                      {"provider": "9router", "model": "cx/gpt-6.1-terra"},
                      {"provider": "custom:kimi-for-coding", "model": "kimi-k2.7-code"},
                  ]},
    }
    assert declared_provider_models("9router", None, None, config=config) == ["cx/gpt-6.1-terra"]
    assert declared_provider_models("custom:kimi-for-coding", None, None, config=config) == ["kimi-k2.7-code"]
    # The default pick declares its own provider's model.
    assert declared_provider_models("custom:cliproxy-canary", None, None, config=config) == ["gpt-6.1-terra"]
    # Nothing declares anything for this one: still no declared list.
    assert declared_provider_models("fireworks", None, None, config=config) is None
