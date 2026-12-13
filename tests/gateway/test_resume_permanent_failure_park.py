"""A permanently-failed turn must not replay on the next gateway restart (2026-12-13 resume storm).

After repeated unclean exits the gateway auto-resumed every interrupted session whose persisted
pending input re-entered a dead provider route; each failed replay KEPT the durable ``resume_pending``
marker (only a successful turn cleared it, ``_should_clear_resume_pending_after_turn``), so every
restart replayed the same doomed turn again until the freshness window expired.

The error classifier's verdict already rides on the finished turn result as ``failure_retryable``
(``bool(classified.retryable)`` — the same key ``bot_loop_guard.settle_turn`` reads): model-not-found
404s classify as ``model_not_found, retryable=False`` (commit 33a4e96e574) and 403 plan/permission
refusals settle on a ``billing``/permission verdict that is also ``retryable=False``. This file pins
that a failed, non-interrupted turn whose verdict is EXPLICITLY non-retryable drops ``resume_pending``
at settle time, while a retryable failure, a missing verdict, an interrupted result and the
recoverable context-pressure classes keep it (interrupted turns still resume as before via
``recover_interrupted_turns``).
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.run import _turn_failed_permanently
from gateway.run_turn_persistence import GatewayTurnPersistenceMixin
from gateway.session import AsyncSessionStore, SessionSource, SessionStore


# ---------------------------------------------------------------------------
# The predicate: the classifier's verdict, nothing else
# ---------------------------------------------------------------------------


def test_permanent_failure_table():
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": False, "failure_reason": "model_not_found"}) is True
    # The 403 plan/refusal shape settles on a billing/permission verdict, retryable=False.
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": False, "failure_reason": "billing"}) is True
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": False, "failure_reason": "auth"}) is True
    # Retryable verdicts resume as before.
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": True, "failure_reason": "rate_limit"}) is False
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": True, "failure_reason": "timeout"}) is False
    # A missing verdict never parks: old results keep the old keep-marker behaviour.
    assert _turn_failed_permanently({"failed": True, "error": "boom"}) is False
    assert _turn_failed_permanently({"failed": True, "failure_retryable": None}) is False
    # Interrupted results are never permanent (they resume via recover_interrupted_turns).
    assert _turn_failed_permanently({"interrupted": True, "failed": True, "failure_retryable": False}) is False
    # Recoverable context-pressure classes retry after compression, they do not park.
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": False, "failure_reason": "context_overflow",
         "compression_exhausted": True}) is False
    assert _turn_failed_permanently(
        {"failed": True, "failure_retryable": False, "failure_reason": "context_overflow",
         "compression_deferred": True}) is False
    # Successes are not failures.
    assert _turn_failed_permanently({"completed": True, "final_response": "done"}) is False
    assert _turn_failed_permanently(None) is False


def test_explicit_false_verdict_parks_even_as_partial():
    """A partial result that failed permanently still parks: replaying re-enters the same dead route."""
    assert _turn_failed_permanently(
        {"failed": True, "partial": True, "failure_retryable": False, "failure_reason": "billing"}) is True


# ---------------------------------------------------------------------------
# Settle-time behaviour through the real session store
# ---------------------------------------------------------------------------


def _make_store(tmp_path) -> SessionStore:
    return SessionStore(sessions_dir=tmp_path, config=GatewayConfig())


def _make_source(platform=Platform.TELEGRAM, chat_id="123", user_id="u1"):
    return SessionSource(platform=platform, chat_id=chat_id, user_id=user_id)


def _fake_runner(store: SessionStore) -> SimpleNamespace:
    """The attributes ``_hmwa_shape_agent_response`` touches for these results."""
    return SimpleNamespace(
        async_session_store=AsyncSessionStore(store),
        _is_intentional_silence=MagicMock(return_value=False),
        _clear_restart_failure_count=AsyncMock(),
    )


async def _settle(store: SessionStore, agent_result: dict) -> tuple[SimpleNamespace, object]:
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_resume_pending(entry.session_key, reason="restart_interrupted")
    assert store._entries[entry.session_key].resume_pending is True

    fake = _fake_runner(store)
    result = await GatewayTurnPersistenceMixin._hmwa_shape_agent_response(
        fake, agent_result, source, history=[], session_entry=entry, session_key=entry.session_key,
        _quick_key="k", run_generation=1, _run_start_session_id=entry.session_id,
        _platform_name="telegram", _msg_start_time=0.0,
    )
    assert isinstance(result, tuple)
    return fake, entry


def test_settle_drops_resume_pending_after_permanent_failure(tmp_path):
    store = _make_store(tmp_path)
    _, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False,
        "failure_retryable": False, "failure_reason": "model_not_found", "error": "404",
    }))
    assert entry.resume_pending is False


def test_settle_drops_resume_pending_after_permanent_403_plan_refusal(tmp_path):
    store = _make_store(tmp_path)
    fake, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False,
        "failure_retryable": False, "failure_reason": "billing", "error": "403",
    }))
    assert entry.resume_pending is False
    assert fake.async_session_store._store is store


def test_settle_keeps_resume_pending_after_retryable_failure(tmp_path):
    store = _make_store(tmp_path)
    _, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False,
        "failure_retryable": True, "failure_reason": "rate_limit", "error": "429",
    }))
    assert entry.resume_pending is True


def test_settle_keeps_resume_pending_when_verdict_missing(tmp_path):
    store = _make_store(tmp_path)
    _, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False, "error": "tool abort",
    }))
    assert entry.resume_pending is True


def test_settle_keeps_resume_pending_on_interrupted_result(tmp_path):
    """An interrupted in-flight turn must still resume as today: the marker survives."""
    store = _make_store(tmp_path)
    _, entry = asyncio.run(_settle(store, {
        "final_response": "", "interrupted": True, "completed": False,
        "failure_retryable": False, "failure_reason": "model_not_found",
    }))
    assert entry.resume_pending is True


def test_settle_keeps_resume_pending_on_context_pressure_failure(tmp_path):
    store = _make_store(tmp_path)
    _, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False,
        "failure_retryable": False, "failure_reason": "context_overflow",
        "compression_exhausted": True, "error": "context",
    }))
    assert entry.resume_pending is True


def test_settle_clears_resume_pending_on_success(tmp_path):
    store = _make_store(tmp_path)
    fake, entry = asyncio.run(_settle(store, {
        "final_response": "done", "completed": True, "api_calls": 1, "messages": [],
    }))
    assert entry.resume_pending is False
    fake._clear_restart_failure_count.assert_awaited_once()


def test_parked_session_is_not_a_resume_candidate(tmp_path, monkeypatch):
    """The boot replay loop feeds off ``resume_pending_candidates``: a parked session must not reappear."""
    from gateway.run_restored_delivery import resume_pending_candidates

    monkeypatch.setattr("gateway.restart_loop_guard.check_and_record", lambda *a, **k: False)
    store = _make_store(tmp_path)
    source = _make_source()
    entry = store.get_or_create_session(source)
    store.mark_resume_pending(entry.session_key, reason="restart_interrupted")
    runner = SimpleNamespace(
        session_store=store,
        _AUTO_RESUME_REASONS={"restart_timeout", "shutdown_timeout", "restart_interrupted"},
        _primary_adapters=dict,
        _restart_loop_guard_config=lambda: (5, 600.0, 10.0),
    )
    assert [c.session_key for c in resume_pending_candidates(runner) or []] == [entry.session_key]

    fake, entry = asyncio.run(_settle(store, {
        "final_response": "(empty)", "failed": True, "completed": False,
        "failure_retryable": False, "failure_reason": "model_not_found", "error": "404",
    }))
    del fake
    assert resume_pending_candidates(runner) == []
