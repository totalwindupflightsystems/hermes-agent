"""GW-10 follow-up: a lost API turn settles as interrupted too.

An API-delivered turn (principal ``api``, a top-level ``api_turn_v1`` envelope) fenced
``unknown`` across an owner restart left its session's FIFO paused forever: the caller got its
admission ack exactly like a webhook provider, so nobody in a viewer can be asked to resend,
and a fleet client rarely comes back to ``/discard``. Such a row settles ``interrupted`` through
the same fenced resolution, and the queued followers run. A person's own row still pauses.
Real ``SessionStore`` SQLite, two real owner epochs; no store monkeypatching.
"""
import logging
import queue
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.session import SessionSource, SessionStore
from gateway.session_authority import LiveSession, initialize_session_authority
from gateway.session_contract import SessionRef, Submission
from gateway.session_controls import AuthorityConnection
from gateway.session_unattended_unknown import nobody_to_resend
from tests.fixtures.storage_read import transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.waiting import async_wait_until


class Peer:
    def __init__(self):
        self.frames = queue.Queue()

    def write(self, frame):
        self.frames.put(frame)
        return True


def _runner(tmp_path, monkeypatch, executed):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    store = SessionStore(tmp_path / 'sessions', GatewayConfig())

    async def answer(event):
        from gateway.session_results import execution_result
        executed.append(event.text)
        execution_result.get()['result'] = {'final_response': 'ACK_' + event.text, 'completed': True, 'messages': []}
        return 'ACK_' + event.text

    runner = SimpleNamespace(_session_db=store.persistence, session_store=store, _draining=False,
                             _handle_message=answer, _adapter_for_source=lambda source: None)
    return store, runner


async def _lost_head_then_restart(tmp_path, monkeypatch, executed, admit_head):
    """Owner 1 admits an API head (via ``admit_head``) and a person's follower, claims the head,
    dies. Owner 2 starts on the same store. Returns (store, owner2, head_id, follower_id)."""
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='gw10')
    seed_session(db, 's', 'telegram')
    first = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    first.sessions['s'] = LiveSession(source, 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(first, Peer(), {'user_id': 'human'}).actor
    first._schedule = lambda ref: None
    head_id = await admit_head(first, actor, ref)
    follower = await first.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    claimed = db.admissions.claim(epoch=first.epoch, session_id='s')
    assert claimed.admission_id == head_id
    seed_messages(db, 's', {'role': 'user', 'content': 'HEAD'})  # the lost turn got as far as its user row
    second = await initialize_session_authority(runner, profile_id='p', instance_id='owner-2')
    second.sessions['s'] = LiveSession(source, 's')
    return store, second, head_id, follower.admission_id


async def _api_turn_head(authority, _actor, _ref):
    # An API turn as ``session_api_turn`` writes it: principal ``api`` and a top-level
    # ``api_turn_v1`` envelope. The caller got its admission ack; nobody can resend it.
    row, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='api', session_id='s', request_id='api-turn-1',
        payload={'text': 'HEAD', 'api_turn_v1': {'settings': {}}})
    return row.admission_id


async def _api_envelope_other_principal_head(authority, _actor, _ref):
    # The envelope alone names the delivery class: an ``api_turn_v1`` payload is unacknowledgeable
    # no matter which principal id future API surfaces stamp it with.
    row, _created = authority.persistence.admissions.admit(
        epoch=authority.epoch, principal_id='api:mirror', session_id='s', request_id='api-turn-1',
        payload={'text': 'HEAD', 'api_turn_v1': {'settings': {}}})
    return row.admission_id


def _statuses(db):
    return {r.admission_id: (r.status, r.outcome) for r in db.admissions.list(session_id='s', pending_only=False)}


def test_nobody_to_resend_row_shapes():
    from persistence.authority.vocabulary import API_PRINCIPAL_ID, CRON_PRINCIPAL_ID
    assert API_PRINCIPAL_ID == 'api'
    api_row = {'principal_id': 'api', 'payload': {'text': 'x', 'api_turn_v1': {'settings': {}}}}
    assert nobody_to_resend(api_row)
    # The principal alone is enough (a payload-less internal API turn); the envelope alone is
    # enough (a future principal namespace); a person's row is neither.
    assert nobody_to_resend({'principal_id': 'api', 'payload': {'text': 'x'}})
    assert nobody_to_resend({'principal_id': 'api:mirror', 'payload': api_row['payload']})
    assert not nobody_to_resend({'principal_id': 'uid:1000', 'payload': {'text': 'x'}})
    # The GW-10 classes still resolve through ``is_unattended``.
    assert nobody_to_resend({'principal_id': CRON_PRINCIPAL_ID, 'payload': {'text': 'x'}})
    assert nobody_to_resend({'principal_id': 'automation:agent:main', 'payload': {'text': 'x'}})
    assert nobody_to_resend({'principal_id': 'uid:1000',
                             'payload': {'text': 'x', 'local_automation_v1': {'identity': 'p'}}})


@pytest.mark.asyncio
@pytest.mark.parametrize('admit_head', [_api_turn_head, _api_envelope_other_principal_head],
                         ids=['api_principal', 'api_turn_v1_envelope'])
async def test_unknown_api_turn_settles_interrupted_and_fifo_moves_on(tmp_path, monkeypatch, caplog, admit_head):
    executed = []
    with caplog.at_level(logging.WARNING):
        store, authority, head_id, follower_id = await _lost_head_then_restart(tmp_path, monkeypatch, executed, admit_head)
    try:
        assert 'unknown_execution' not in caplog.text  # settled, so no lost-turn barrier to warn about
        # The restart settled the lost API turn: terminal/interrupted, never `unknown`.
        assert _statuses(authority.persistence)[head_id] == ('terminal', 'interrupted')
        authority._schedule(SessionRef('p', 's'))
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        # The follower ran exactly once; the API input was never replayed.
        assert executed == ['FOLLOWER']
        assert _statuses(authority.persistence)[follower_id] == ('terminal', 'completed')
        # A Hermes notice in the transcript says the interrupted turn will not run again.
        messages = transcript_rows(authority.persistence, 's')
        notices = [m for m in messages if m.get('display_kind') == 'failed_turn']
        assert notices and 'interrupt' in notices[0]['content'].lower(), messages
    finally:
        store.close_all_db_handles()


@pytest.mark.asyncio
async def test_api_turn_fenced_unknown_in_this_owner_settles_on_the_drain(tmp_path, monkeypatch):
    """The drain path: an API head this owner fences ``unknown`` (a lost managed worker commits
    that verdict without a restart) settles on the next claim instead of pausing."""
    executed = []
    store, runner = _runner(tmp_path, monkeypatch, executed)
    db = store.persistence
    source = SessionSource(platform=Platform.TELEGRAM, chat_id='gw10')
    seed_session(db, 's', 'telegram')
    authority = await initialize_session_authority(runner, profile_id='p', instance_id='owner-1')
    authority.sessions['s'] = LiveSession(source, 's')
    ref = SessionRef('p', 's')
    actor = AuthorityConnection(authority, Peer(), {'user_id': 'human'}).actor
    authority._schedule = lambda ref: None
    head_id = await _api_turn_head(authority, actor, ref)
    follower = await authority.submit(actor, Submission('follower', ref, {'text': 'FOLLOWER'}, 'queue'))
    claimed = db.admissions.claim(epoch=authority.epoch, session_id='s')
    assert claimed.admission_id == head_id
    # The managed-worker verdict: the claimed row is committed ``unknown`` under this same epoch.
    assert db.admissions.mark_unknown(epoch=authority.epoch, admission_id=head_id, generation=claimed.generation) == 'unknown'
    try:
        del authority._schedule
        authority._schedule(ref)
        live = authority.sessions['s']
        await async_wait_until(lambda: live.task is not None and live.task.done(), what='drain finished')
        assert executed == ['FOLLOWER']
        statuses = _statuses(db)
        assert statuses[head_id] == ('terminal', 'interrupted')
        assert statuses[follower.admission_id] == ('terminal', 'completed')
    finally:
        store.close_all_db_handles()
