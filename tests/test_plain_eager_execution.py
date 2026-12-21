"""``plain_eager_execution()`` and ``HookOutput._trusted``."""

from __future__ import annotations

import dataclasses
import os
import warnings

import pytest
import torch

from tests._requirements import require_cuda


@pytest.mark.cpu
def test_plain_eager_execution_is_true_in_plain_code() -> None:
    from dmi.hooks.record import plain_eager_execution

    assert plain_eager_execution() is True


@pytest.mark.cpu
def test_plain_eager_execution_is_false_under_profiler() -> None:
    from dmi.hooks.record import plain_eager_execution

    with torch.autograd.profiler.profile():
        inside = plain_eager_execution()
    assert inside is False
    assert plain_eager_execution() is True


@pytest.mark.cpu
def test_plain_eager_execution_is_false_while_compiling() -> None:
    from dmi.hooks.record import plain_eager_execution

    def body(x):
        return x + (1 if plain_eager_execution() else 0)

    x = torch.arange(4, dtype=torch.float32)
    torch._dynamo.reset()
    compiled = torch.compile(body, backend="eager", fullgraph=True)
    assert torch.equal(compiled(x), x)
    assert torch.equal(body(x), x + 1)
    assert plain_eager_execution() is True


@pytest.mark.cpu
@pytest.mark.skipif(os.environ.get("PYTORCH_JIT") == "0", reason="TorchScript disabled")
def test_plain_eager_execution_is_false_under_jit_trace(monkeypatch) -> None:
    from dmi.hooks.record import plain_eager_execution

    seen: list[bool] = []

    def body(x):
        seen.append(plain_eager_execution())
        return x * 2

    if hasattr(torch.jit, "trace"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.jit.trace(body, torch.ones(2), check_trace=False)
    else:
        # Newer torch has no torch.jit.trace; set the tracing state it reads.
        with monkeypatch.context() as m:
            m.setattr(torch._C, "_get_tracing_state", lambda: object())
            body(torch.ones(2))
    assert seen == [False]
    assert plain_eager_execution() is True


@pytest.mark.gpu
@require_cuda()
def test_plain_eager_execution_is_false_during_cuda_graph_capture() -> None:
    from dmi.hooks.record import plain_eager_execution

    seen: list[bool] = []
    x = torch.ones(4, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        y = x * 2  # warm-up outside capture
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        seen.append(plain_eager_execution())
        y = x * 2
    graph.replay()
    torch.cuda.synchronize()
    assert seen == [False]
    assert torch.equal(y, torch.full((4,), 2.0, device="cuda"))
    assert plain_eager_execution() is True


@pytest.mark.cpu
def test_trusted_hook_output_keeps_the_given_objects() -> None:
    from dmi.hooks.record import HookOutput

    t = torch.arange(3)
    meta = (torch.zeros(1),)
    out = HookOutput._trusted(t, meta)
    assert type(out) is HookOutput
    assert out.tensor is t
    assert out.producer_meta is meta
    checked = HookOutput(t, meta)
    assert out == checked
    assert hash(out) == hash(checked)
    with pytest.raises(dataclasses.FrozenInstanceError):
        out.tensor = torch.ones(1)  # type: ignore[misc]
    assert not hasattr(out, "__dict__")


@pytest.mark.cpu
def test_trusted_hook_output_skips_post_init(monkeypatch) -> None:
    from dmi.hooks.record import HookOutput

    calls: list[object] = []
    original = HookOutput.__post_init__

    def spy(self):
        calls.append(self)
        original(self)

    monkeypatch.setattr(HookOutput, "__post_init__", spy)
    t = torch.arange(3)
    HookOutput(t, ())
    assert len(calls) == 1
    meta = [torch.zeros(1)]
    out = HookOutput._trusted(t, meta)  # type: ignore[arg-type]
    assert len(calls) == 1
    assert out.producer_meta is meta


@pytest.mark.cpu
def test_plain_eager_execution_export_scope() -> None:
    import dmi.api.v1 as v1
    from dmi.hooks import record

    assert "plain_eager_execution" in record.__all__
    assert "plain_eager_execution" not in v1.__all__
    assert not hasattr(v1, "plain_eager_execution")
