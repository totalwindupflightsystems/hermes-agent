"""BT-094: the gateway rebuilds MemoryManagers every few minutes (agent-cache eviction →
release_soft → shutdown_all), and every rebuild used to lazily create a FRESH single-worker
"mem-sync" executor. The old worker thread lingered while its FIFO tail drained (a provider
call can take ~30s under the stuck-call gate) and lingered forever when a provider call never
returned — Python cannot stop a thread: 15 orphaned mem-sync_0 threads were alive in a 46h
gateway. The recreate path now reuses ONE process-wide executor, so manager lifecycles no
longer create, abandon, or grow it."""
import threading

import agent.memory_manager as mm
from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider


class _CountingProvider(MemoryProvider):
    def __init__(self):
        self.sync_calls = 0
        self.worker_names = []

    @property
    def name(self):
        return "counting"

    def initialize(self, session_id: str = "", **kwargs) -> None:
        pass

    def is_available(self) -> bool:
        return True

    def system_prompt_block(self) -> str:
        return ""

    def prefetch(self, query, *, session_id: str = "") -> str:
        return ""

    def get_tool_schemas(self):
        return []

    def queue_prefetch(self, query, *, session_id: str = "") -> None:
        pass

    def sync_turn(self, user_content, assistant_content, *, session_id: str = "") -> None:
        self.sync_calls += 1
        self.worker_names.append(threading.current_thread().name)


def _mem_sync_threads():
    return [t for t in threading.enumerate() if t.name.startswith("mem-sync")]


def test_manager_recreation_reuses_one_process_wide_executor():
    """Rebuilding managers (the gateway's agent-cache eviction cycle) must neither create a new
    executor nor grow the mem-sync thread family: one executor lives per process, and the
    mem_sync_thread_count() metric reads that live family."""
    provider = _CountingProvider()
    executors = []
    for turn in range(6):
        mgr = MemoryManager()
        mgr.add_provider(provider)
        mgr.sync_all(f"turn {turn}", "reply")
        assert mgr.flush_pending(timeout=5)
        executors.append(mm._shared_sync_executor())
        mgr.shutdown_all()

    # One shared executor for every manager lifecycle...
    assert all(e is executors[0] for e in executors)
    assert executors[0] is mm._SHARED_SYNC_EXECUTOR
    # ...so six rebuild cycles grew no executor family: the census is bounded by the shared
    # executor's worker cap, not by the number of rebuilt managers.
    assert len(_mem_sync_threads()) <= mm._MAX_INFLIGHT_CALLS
    # Every write ran on a mem-sync worker of that executor.
    assert provider.sync_calls == 6
    assert all(name.startswith("mem-sync") for name in provider.worker_names)
    # The BT-094 metric reports the same live family the census sees.
    assert mm.mem_sync_thread_count() == len(_mem_sync_threads())


def test_drain_keeps_executor_alive_and_reports_thread_metric():
    """shutdown_all() abandons only this manager's futures; the shared executor stays usable for
    the next manager (the old code shut its per-manager executor down and rebuilt it later), and
    the drain snapshot exposes the live mem-sync thread count."""
    provider = _CountingProvider()
    first = MemoryManager()
    first.add_provider(provider)
    first.sync_all("hello", "hi")
    assert first.flush_pending(timeout=5)
    first.shutdown_all()
    assert first.shutdown_drain_state["status"] == "drained"
    assert isinstance(first.shutdown_drain_state.get("mem_sync_threads"), int)

    # A manager rebuilt after the drain still writes through the same shared executor.
    second = MemoryManager()
    second.add_provider(provider)
    second.sync_all("after rebuild", "reply")
    assert second.flush_pending(timeout=5)
    assert provider.sync_calls == 2
    assert all(name.startswith("mem-sync") for name in provider.worker_names)
    second.shutdown_all()
    assert mm._shared_sync_executor() is not None
