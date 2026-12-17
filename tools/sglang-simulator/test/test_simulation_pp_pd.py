"""Focused unit tests for PP>1 BLOCKING disaggregation handoff and page bytes."""

from types import SimpleNamespace

from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.disaggregation import (
    _full_model_page_bytes,
    _wall_clock_endpoints,
)
from sglang_simulator.spec import ModelInfo


def test_pp_full_model_page_bytes(monkeypatch):
    kv_item_lens = [4096, 4096]

    # Single stage preserves exact local byte size.
    assert (
        _full_model_page_bytes(kv_item_lens=kv_item_lens, pp_rank=0, pp_size=1) == 8192
    )

    # Even 60-layer PP=2 scales stage 0 (30 layers) by 2x.
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=60, hidden_size=8192
            )
        ),
    )
    assert (
        _full_model_page_bytes(kv_item_lens=kv_item_lens, pp_rank=0, pp_size=2) == 16384
    )

    # Uneven 94-layer PP=4 (23, 23, 24, 24) scales stage 0 by 94/23.
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=94, hidden_size=8192
            )
        ),
    )
    assert _full_model_page_bytes(
        kv_item_lens=kv_item_lens, pp_rank=0, pp_size=4
    ) == round(8192 / (23 / 94))


def test_blocking_pd_handoff_gates_on_pp_rank_zero(monkeypatch):
    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    created_connections: list[tuple[str, bool]] = []

    class _FakeConnection:
        def __init__(self, address: str, decode: bool = False):
            created_connections.append((address, decode))
            self.sent: list[tuple] = []

        def send(self, op, room, *payload):
            self.sent.append((op, room, *payload))
            return True

        def abort(self, room):
            pass

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False

        def send(self, kv_indices, *args, **kwargs):
            self.has_sent = True

        def abort(self):
            pass

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = True

        def abort(self):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _FakeConnection,
    )
    monkeypatch.setattr(
        ConfigManager,
        "get_model_info",
        classmethod(
            lambda cls: ModelInfo(
                model_path="stub", num_hidden_layers=60, hidden_size=8192
            )
        ),
    )

    sender_cls, create_receiver = _wall_clock_endpoints(
        _FakeSenderBase, _FakeReceiverBase
    )

    class _StubEstimator:
        alpha = 0.001
        bandwidth = 1e9

        def est_excursion(self, nbytes, room, wave_index):
            return 0.0

        def finish_request(self, room):
            pass

    mgr = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        kv_args=SimpleNamespace(kv_item_lens=[2048, 2048]),
    )

    # PP rank 0 opens the connection and scales page_bytes to full-model size.
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=2):
        s0 = sender_cls(mgr, "127.0.0.1:8998", 101)
        assert s0.connection is not None
        assert s0.page_bytes == 8192
        r0 = create_receiver(mgr, "127.0.0.1:8998", 101)
        assert r0.connection is not None
    assert len(created_connections) == 1

    # PP rank 1 does not open a duplicate connection or overwrite PP rank 0's peer.
    mgr_rank1 = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        kv_args=SimpleNamespace(kv_item_lens=[2048, 2048]),
    )
    with get_parallel().override(attn_tp_rank=0, pp_rank=1, pp_size=2):
        s1 = sender_cls(mgr_rank1, "127.0.0.1:8998", 101)
        assert s1.connection is None
        assert s1.handoff() == KVPoll.Success
        r1 = create_receiver(mgr_rank1, "127.0.0.1:8998", 101)
        assert r1.connection is None
        assert r1.handoff() == KVPoll.Success
    assert len(created_connections) == 1


def test_initial_bootstrap_handoff_bounded_poll(monkeypatch):
    from concurrent.futures import Future

    from sglang_simulator.simulation.sglang.disaggregation import _RoomConnection

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    # 1. _RoomConnection.poll(wait_ms>0, target=...) waits for loopback reply
    #    that poll(0) misses, and exits as soon as target completes.
    class _DelayedSocket:
        def __init__(self):
            self.poll_timeouts: list[int] = []
            self.ready: list[tuple[bytes, bytes]] = []

        def send_multipart(self, frames, flags=0):
            return None

        def poll(self, timeout=0):
            self.poll_timeouts.append(timeout)
            if self.ready:
                return 1
            if timeout > 0:
                self.ready.append((b"42", b"ok"))
                return 1
            return 0

        def recv_multipart(self):
            return self.ready.pop(0)

    sock = _DelayedSocket()
    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._connect",
        lambda _endpoint: sock,
    )
    conn = _RoomConnection("tcp://127.0.0.1:8998", decode=False)
    fut = conn.arrive(b"P", b"42")
    conn.poll(wait_ms=0, target=fut)
    assert not fut.done()
    conn.poll(wait_ms=5, target=fut)
    assert fut.done() and fut.result() is True
    assert any(t > 0 for t in sock.poll_timeouts)

    # 2. Handoff uses bounded wait ONLY on the first unmatched bootstrap poll;
    #    repeated unmatched polls and post-match finish() polls stay non-blocking.
    poll_calls: list[int] = []

    class _RecordingConn:
        def __init__(self, address: str, *, decode: bool):
            self.pending: dict[bytes, Future] = {}

        def arrive(self, op, room):
            f: Future = Future()
            self.pending[room] = f
            return f

        def poll(self, wait_ms=0, target=None):
            poll_calls.append(wait_ms)
            if wait_ms > 0 and target is not None and not target.done():
                target.set_result(True)

        def send(self, op, room, *payload):
            return True

        def abort(self, room):
            self.pending.pop(room, None)

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False

        def send(self, kv_indices, *args, **kwargs):
            self.has_sent = True

        def abort(self):
            pass

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = True

        def abort(self):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _RecordingConn,
    )
    sender_cls, _ = _wall_clock_endpoints(_FakeSenderBase, _FakeReceiverBase)
    mgr = SimpleNamespace(
        connections={},
        estimator=None,
        kv_args=SimpleNamespace(kv_item_lens=[2048]),
    )
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=1):
        sender = sender_cls(mgr, "127.0.0.1:8998", 77)
        assert sender.handoff() == KVPoll.Success
        assert poll_calls == [5]
        # Post-match finish() must poll non-blocking (wait_ms=0).
        assert sender.finish() == KVPoll.Transferring
        assert poll_calls == [5, 0]


def test_receiver_send_metadata_starts_bootstrap_immediately(monkeypatch):
    from concurrent.futures import Future

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    arrivals: list[tuple[bytes, bytes]] = []
    poll_calls: list[int] = []

    class _TrackingConn:
        def __init__(self, address: str, *, decode: bool):
            self.pending: dict[bytes, Future] = {}

        def arrive(self, op, room):
            arrivals.append((op, room))
            f: Future = Future()
            if op == b"D":
                f.set_result(True)
            self.pending[room] = f
            return f

        def poll(self, wait_ms=0, target=None):
            poll_calls.append(wait_ms)

        def send(self, op, room, *payload):
            return True

        def abort(self, room):
            self.pending.pop(room, None)

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False

        def abort(self):
            pass

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = False

        def send_metadata(self, *args, **kwargs):
            self.has_sent_metadata = True

        def poll(self):
            return KVPoll.WaitingForInput

        def abort(self):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _TrackingConn,
    )
    _, create_receiver = _wall_clock_endpoints(_FakeSenderBase, _FakeReceiverBase)
    mgr = SimpleNamespace(connections={})
    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=1):
        receiver = create_receiver(mgr, "127.0.0.1:8998", 88)
        assert arrivals == []
        # send_metadata must emit b"D" immediately without polling or blocking.
        receiver.send_metadata([], 0)
        assert arrivals == [(b"D", b"88")]
        assert poll_calls == []
        # Subsequent poll() consumes the already-started bootstrap non-blocking
        # and transitions straight into b"finish".
        assert receiver.poll() == KVPoll.Transferring
        assert arrivals == [(b"D", b"88"), (b"finish", b"88")]
        assert poll_calls == [0, 0]


def test_sender_send_emits_finish_only_on_final_chunk(monkeypatch):
    from concurrent.futures import Future

    from sglang.srt.disaggregation.base.conn import KVPoll
    from sglang.srt.runtime_context import get_parallel

    events: list[tuple] = []
    fail_wave = False

    class _TrackingConn:
        def __init__(self, address: str, *, decode: bool):
            self.pending: dict[bytes, Future] = {}

        def arrive(self, op, room):
            events.append(("arrive", op, room))
            f: Future = Future()
            if op == b"P":
                f.set_result(True)
            self.pending[room] = f
            return f

        def poll(self, wait_ms=0, target=None):
            events.append(("poll", wait_ms))

        def send(self, op, room, *payload):
            events.append(("send", op, room))
            return not fail_wave

        def abort(self, room):
            events.append(("abort", room))
            self.pending.pop(room, None)

    class _FakeSenderBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent = False
            self.inited = False

        def init(self, num_kv_indices, aux_index=None):
            self.inited = True

        def send(self, kv_indices, *args, **kwargs):
            self.has_sent = True

        def poll(self):
            return KVPoll.WaitingForInput

        def abort(self):
            self.conclude_state = KVPoll.Failed

    class _FakeReceiverBase:
        def __init__(self, mgr, bootstrap_addr, bootstrap_room, **kwargs):
            self.bootstrap_room = bootstrap_room
            self.conclude_state = None
            self.has_sent_metadata = True

        def abort(self):
            pass

    class _StubEstimator:
        alpha = 0.001
        bandwidth = 1e9

        def est_excursion(self, nbytes, room, wave_index):
            return 0.0

        def finish_request(self, room):
            pass

    monkeypatch.setattr(
        "sglang_simulator.simulation.sglang.disaggregation._RoomConnection",
        _TrackingConn,
    )
    sender_cls, _ = _wall_clock_endpoints(_FakeSenderBase, _FakeReceiverBase)
    mgr = SimpleNamespace(
        connections={},
        estimator=_StubEstimator(),
        kv_args=SimpleNamespace(kv_item_lens=[2048]),
    )

    with get_parallel().override(attn_tp_rank=0, pp_rank=0, pp_size=1):
        # 1. Chunked prefill: only the final chunk triggers b"finish" after b"wave".
        sender = sender_cls(mgr, "127.0.0.1:8998", 91)
        assert sender.poll() == KVPoll.WaitingForInput
        assert sender.matched is True
        events.clear()

        sender.init(num_kv_indices=6, aux_index=0)
        sender.send([0, 1])
        sender.send([2, 3])
        assert events == [("send", b"wave", b"91"), ("send", b"wave", b"91")]
        assert sender.reply is None

        sender.send([4, 5])
        assert events == [
            ("send", b"wave", b"91"),
            ("send", b"wave", b"91"),
            ("send", b"wave", b"91"),
            ("arrive", b"finish", b"91"),
        ]
        assert sender.reply is not None

        # Subsequent poll() reuses the existing finish reply without resending.
        sender.reply.set_result(True)
        assert sender.poll() == KVPoll.Success
        assert [e for e in events if e[0] == "arrive"] == [("arrive", b"finish", b"91")]

        # 2. Failed b"wave" send aborts immediately without emitting b"finish".
        events.clear()
        s_fail = sender_cls(mgr, "127.0.0.1:8998", 92)
        assert s_fail.poll() == KVPoll.WaitingForInput
        events.clear()
        fail_wave = True
        s_fail.init(num_kv_indices=2)
        s_fail.send([0, 1])
        assert s_fail.conclude_state == KVPoll.Failed
        assert s_fail.wave_index == 0
        assert ("arrive", b"finish", b"92") not in events

        # 3. Unmatched sender skips finish in send(); poll() completes handshake.
        fail_wave = False
        events.clear()
        s_unmatched = sender_cls(mgr, "127.0.0.1:8998", 93)
        s_unmatched.init(num_kv_indices=2)
        s_unmatched.send([0, 1])
        assert events == [("send", b"wave", b"93")]
        assert s_unmatched.reply is None
