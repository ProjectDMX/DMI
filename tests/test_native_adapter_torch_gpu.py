"""The torch adapter refuses a CUDA payload handed to it directly.

The ring never passes device memory to a sink, so only a direct caller of
NativePackSink can reach this check.
"""

from __future__ import annotations

import pytest
import torch

from tests._requirements import require_cuda
from tests.test_native_adapter_torch import LAYOUT, _make_sink, _meta, _row

pytestmark = pytest.mark.gpu


@require_cuda()
def test_non_cpu_tensor_is_refused(tmp_path):
    sink, lease = _make_sink(tmp_path)
    payload = torch.zeros(16, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="CPU"):
        sink.submit_envelope(
            LAYOUT, [_row(_meta(0), 0, None, "float32")],
            payload,
        )
