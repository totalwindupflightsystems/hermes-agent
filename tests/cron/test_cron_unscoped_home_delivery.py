"""Unscoped secret reads during cron delivery resolution must degrade, not wedge.

The cron receipt-recovery tail (scheduler_authority.reconcile_pending) re-delivers a
recovered fire's output with no per-profile secret scope bound. While multiplexing is
active every home-target read fail-closes (agent.secret_scope.UnscopedSecretError), the
exception escapes ``_save_compose_deliver``'s unresolved-origin probe (scheduler.py),
and the receipt defers forever — reconcile retries it every pass, the job stays paused,
and the log fills with tracebacks. Degrade an unscoped read exactly like an unset
variable (the same answer a scoped profile without the var returns); never fall through
to ``os.environ``, which is the cross-profile leak the fail-closed raise exists to
prevent.
"""

import pytest

from agent import secret_scope
from cron.scheduler_delivery import _home_env_lookup, _resolve_delivery_targets


@pytest.fixture()
def unscoped_multiplex(monkeypatch):
    """Multiplexing active, no scope bound, no launch-body scope: the crash state."""
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: True)
    monkeypatch.setattr(secret_scope, "_bound_secrets", lambda: None)
    monkeypatch.setattr(secret_scope, "_is_global_env", lambda name: False)


def test_unscoped_home_lookup_degrades_to_unset(unscoped_multiplex, monkeypatch):
    """A profile-secret env read with no scope returns '' instead of raising."""
    monkeypatch.setenv("MATRIX_HOME_ROOM", "host-environ-value")
    assert _home_env_lookup("MATRIX_HOME_ROOM") == ""
    assert _home_env_lookup("MATRIX_HOME_ROOM", "_THREAD_ID", strip=True) == ""


def test_scoped_or_inactive_multiplex_behavior_unchanged(monkeypatch):
    """Without multiplexing, the env fall-through still works (single-profile deploys)."""
    monkeypatch.setattr(secret_scope, "is_multiplex_active", lambda: False)
    monkeypatch.setattr(secret_scope, "_bound_secrets", lambda: None)
    monkeypatch.setattr(secret_scope, "_is_global_env", lambda name: False)
    monkeypatch.setenv("MATRIX_HOME_ROOM", "host-environ-value")
    assert _home_env_lookup("MATRIX_HOME_ROOM") == "host-environ-value"


def test_origin_fallback_survives_unscoped_homes(unscoped_multiplex, monkeypatch):
    """deliver=origin with no origin and unscoped home reads resolves to no target,
    collecting no false skip notes, instead of raising out of target resolution."""
    from cron import scheduler_delivery as sd

    monkeypatch.setattr(sd, "_resolve_origin", lambda job: None)
    monkeypatch.setattr(sd, "_iter_home_target_platforms", lambda: ["telegram", "matrix"])
    monkeypatch.setattr(sd, "_unloaded_home_platforms", list)
    monkeypatch.setattr(sd, "_home_target_order", lambda names: list(names))

    skipped: list = []
    targets = _resolve_delivery_targets({"id": "j1", "deliver": "origin"}, skipped=skipped)
    assert targets == []
