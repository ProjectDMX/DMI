"""Ring-based GPU-to-CPU tensor transport for DMI capture.

Tensor metadata is pushed before the producer kernel launches, allowing the
native callback thread to reconstruct tensors without touching Python or the
GIL. Hook definitions and analytical shapes live in :mod:`dmi.hooks.specs`;
this module owns only native-op registration and ring runtime state.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterable, List, Optional, Tuple

import torch
import torch.library

from ..engine import effective_ring_bytes
from ..hooks.dispatch import install_ring_hooks
from ..hooks.specs import *  # noqa: F401,F403 - compatibility re-exports
from ..hooks.specs import (
    _ATTN_SUFFIXES,
    _ATTN_WT_TYPES,
    _HIDDEN_DIM_TYPES,
    _MLP_SUFFIXES,
    _compute_hook_shape,
    _id_by_short,
    compute_hook_shape,
)

if TYPE_CHECKING:
    from ..node_toggle import NodeToggleController


# ---------------------------------------------------------------------------
# Module-level active transport
# ---------------------------------------------------------------------------

_active_transport: Optional["RingTransport"] = None


# ---------------------------------------------------------------------------
# register_fake for ring::producer C++ op
#
# ring::producer is registered via C++ TORCH_LIBRARY (ring_torch_op.cpp) with
# schema  Tensor(a!) -> Tensor(a!).  The fake impl is required for torch.compile
# shape propagation.  We register it after ensuring the .so is loaded.
# ---------------------------------------------------------------------------
try:
    from . import native as _ne
    _ne._load_extension()  # ensure .so is loaded -> registers ring::producer

    # Three fake impls, one per op.  Void schema; pure side-effect.
    # `ring_payload` is the shared `Tensor(a!)` mutation alias -- a view
    # of the engine's GPU payload buffer.  AOT autograd tracks the
    # mutation; successive producer calls form a real R/W chain through
    # this shared tensor, which prevents inductor from DCE-ing the op
    # AND from reordering successive producer launches relative to one
    # another.  No `_register_effectful_op` needed -- the alias is a
    # stronger guarantee than the effect-token hint.
    @torch.library.register_fake("ring::producer")
    def _ring_producer_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        hook_type: int, hook_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::producer_prefix")
    def _ring_producer_prefix_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        row_count: torch.Tensor, row_bytes: int,
        hook_type: int, hook_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::producer_chunked")
    def _ring_producer_chunked_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        chunk_bytes: torch.Tensor,
        hook_type: int, hook_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::producer_gather")
    def _ring_producer_gather_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        seg_table: torch.Tensor, row_bytes: int,
        hook_type: int, hook_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::producer_head")
    def _ring_producer_head_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        seg_table: torch.Tensor, arena: torch.Tensor, K: int,
        hook_type: int, hook_id: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::producer_fused")
    def _ring_producer_fused_fake(
        ring_payload: torch.Tensor, tensor: torch.Tensor,
        gather_table: Optional[torch.Tensor], row_bytes: int,
        head_table: Optional[torch.Tensor],
        arena: torch.Tensor, acc: torch.Tensor, K: int, weight_bf16: int,
        hook_type: int, hook_id: int, head_hook_type: int,
    ) -> None:
        return None

    @torch.library.register_fake("ring::record_producer")
    def _record_producer_fake(
        ring_payload: torch.Tensor,
        tensor: torch.Tensor,
        emit_gate: Optional[torch.Tensor] = None,
        emit_value: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ring::record_producer_prefix")
    def _record_producer_prefix_fake(
        ring_payload: torch.Tensor,
        tensor: torch.Tensor,
        row_count: torch.Tensor,
        row_bytes: int,
        emit_gate: Optional[torch.Tensor] = None,
        emit_value: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ring::record_producer_chunked")
    def _record_producer_chunked_fake(
        ring_payload: torch.Tensor,
        tensor: torch.Tensor,
        chunk_bytes: torch.Tensor,
        emit_gate: Optional[torch.Tensor] = None,
        emit_value: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ring::record_producer_seq_prefix_pack")
    def _record_producer_seq_prefix_pack_fake(
        ring_payload: torch.Tensor,
        tensor: torch.Tensor,
        valid_count: torch.Tensor,
        valid_prefix_sum: torch.Tensor,
        feature_bytes: int,
        emit_gate: Optional[torch.Tensor] = None,
        emit_value: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ring::record_producer_segmented_pack")
    def _record_producer_segmented_pack_fake(
        ring_payload: torch.Tensor,
        tensor: torch.Tensor,
        segment_start: torch.Tensor,
        segment_end: torch.Tensor,
        feature_bytes: int,
        emit_gate: Optional[torch.Tensor] = None,
        emit_value: int = 0,
    ) -> None:
        return None

    @torch.library.register_fake("ring::advance_boundary")
    def _advance_boundary_fake(
        ring_payload: torch.Tensor,
        device_packed_progress: torch.Tensor,
        cpu_visible_packed_progress: torch.Tensor,
    ) -> None:
        return None

    del _ne
except Exception:
    pass


# ---------------------------------------------------------------------------
# kv_dim computation -- cache-type-aware, called before each forward
# ---------------------------------------------------------------------------

def _get_kv_dim(past_key_values: Any, q_len: int, is_static: bool = False) -> int:
    """Return the PHYSICAL key-sequence dimension for shape computation.

    Returns the actual kv_dim that the attention kernel sees, not the logical
    sequence length.  This matters for static/sliding/hybrid caches where
    kv_dim = max_cache_len (fixed pre-allocated buffer), not the current
    token position.

    ASSUMPTION: hooked attention tensors (attn_scores, pattern) have shape
    [batch, heads, q_len, kv_dim] where kv_dim equals the physical cache
    dimension.  This is deterministic given the same input size and cache
    config -- required for correct FIFO metadata matching.

    Args:
        past_key_values: cache object (StaticCache, DynamicCache, or None)
        q_len: query sequence length for this forward step
        is_static: True if cache has fixed physical size (StaticCache,
            SlidingWindowCache, HybridCache).  Caller detects via
            hasattr(past_key_values, 'max_cache_len').
    """
    if past_key_values is None:
        return q_len
    if is_static:
        # Static/sliding/hybrid cache: kv_dim = physical cache size.
        # The attention kernel always sees the full buffer (masked).
        try:
            return int(past_key_values.max_cache_len)
        except Exception:
            pass
    # Dynamic cache: kv_dim = logical length after this step
    try:
        return past_key_values.get_seq_length() + q_len
    except Exception:
        return q_len


# ---------------------------------------------------------------------------
# Analytical shape computation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# RingTransport
# ---------------------------------------------------------------------------

class RingTransport:
    """Manages ring engine + per-step batch context for ring-mode monitoring.

    CUDA-graph-compatible path: install_ring_hooks + pre_push_all_metas.
    Activated when _model_cfg is set and _using_forward_hooks is True.
    """

    def __init__(self, ring_engine: Any) -> None:
        self._ring_engine = ring_engine

        # Cached torch.Tensor view of the engine's GPU payload buffer.
        # Used as the shared `Tensor(a!)` mutation alias passed to every
        # producer op call.  Same physical memory across hooks ->
        # successive producer calls form a real R/W chain in the FX
        # graph, which inductor cannot reorder.  Pinned at engine init;
        # the data_ptr is stable across cudagraph replays.
        self._ring_payload: torch.Tensor = ring_engine.payload_tensor()

        # Effective per-step byte ceiling, min(payload, staging), for the
        # eager safety net.  Both caps are engine-lifetime constants and the
        # native getters are documented startup-only (ring_engine_py.h), so
        # the min is computed once per transport and every HookPoint reuses
        # it instead of answering the same pybind pair per active hook.
        self._effective_cap: Optional[int] = None
        self._d2h_window_marker = None
        self._d2h_window_pattern_defined = False
        self._d2h_window_device_progress: Optional[torch.Tensor] = None
        self._d2h_window_cpu_visible_progress: Optional[torch.Tensor] = None
        window_enabled = getattr(
            ring_engine, "_recurring_d2h_windows_enabled", None
        )
        if window_enabled is not None and bool(window_enabled()):
            # Keyed by the bound enum rather than its current numeric value:
            # a reordered or extended D2HWindowProgressKind would otherwise
            # bind the wrong kernel silently.  Imported here so a module-level
            # attribute access does not force the extension load at import.
            from . import native as _native

            marker_registry = {
                int(_native.D2HWindowProgressKind.PACKED_VERSION_COUNTER):
                    torch.ops.ring.advance_boundary.default,
            }
            marker_kind = int(ring_engine._d2h_window_progress_kind())
            try:
                self._d2h_window_marker = marker_registry[marker_kind]
            except KeyError as exc:
                raise RuntimeError(
                    f"unsupported D2H window progress kind: {marker_kind}"
                ) from exc
            self._d2h_window_device_progress = (
                ring_engine._d2h_window_device_progress_tensor()
            )
            self._d2h_window_cpu_visible_progress = (
                ring_engine._d2h_window_cpu_visible_progress_tensor()
            )

        # Current step context -- set before each forward pass
        self._current_model_id: Optional[str] = None
        self._current_tp_rank: int = 0
        self._current_dp_rank: int = 0
        self._current_ep_rank: int = 0
        self._current_pp_rank: int = 0
        self._current_flattened: bool = False
        self._current_req_ids: Optional[List[str]] = None
        self._current_token_ranges: Optional[List[Tuple[int, int]]] = None
        self._current_dim0_offsets: Optional[List[int]] = None
        self._current_kv_offsets: Optional[List[int]] = None
        self._current_orig_positions: Optional[List[int]] = None
        # Per-HookPoint request-row plans (dmi.hook_rows) for this step,
        # keyed by (hook_type, layer_no); None = every hook uses the step
        # layout.
        self._current_hook_rows: Optional[dict] = None
        self._current_capture_lease: Any = None

        # When True: meta pushes are skipped so the FIFO stays empty.
        # Producer kernel still fires (for CUDA graph capture) but as no-ops.
        self.null_offload: bool = False

        # When True, HookPoint.forward takes the runtime safety-net branch
        # instead of the fast path:
        #   1. fits in current slack (bytes AND a free task entry)
        #                                  -> reserve_one + ring
        #   2. fits after flushing the ring -> flush_and_wait + reserve_one + ring
        #   3. single tensor > ring        -> flush_and_wait + submit_cpu_direct
        # Owned by adaptor_base.before_forward (per-batch reassignment based
        # on prepare_step result and dynamic-spec presence).  Dispatch
        # wrappers and HookPoint.forward read only.
        self.force_eager: bool = False

        # When False, the capture schedule refused the CURRENT step and
        # HookPoint.forward must not dispatch a producer: the driver skipped
        # plan/commit, so nothing reserved ring space and no meta was pushed
        # -- an unrefused producer here would write unreserved bytes and
        # desync the task/meta FIFO. Owned by adaptor_base.before_forward,
        # re-set every step it drives; HookPoint.forward reads only. Steps
        # committed directly (bypassing before_forward) never see False.
        self.capture_step: bool = True

        # New-path state
        self._model_cfg: Optional[ModelShapeConfig] = None
        self._active_specs: List[HookSpec] = []
        self._using_forward_hooks: bool = False

        # Runtime node-toggle controller (dmi.node_toggle), created on first
        # use. None means the toggle is inactive: every active spec fires
        # every step.
        self._toggle: "Optional[NodeToggleController]" = None
        # Per-step gate selector.  The toggle (cudaGraphNodeSetEnabled on
        # captured producer nodes) governs only producers that run inside a
        # replayed graph.  On an eager or prefill step producers run
        # unconditionally, so metadata publication and capacity reservation
        # must use the full active set that step.  The integration sets this
        # per step (True: a toggled graph replays, the gate applies; False:
        # the full active set fires).  Default True so a caller that only
        # replays toggled graphs keeps gating.
        self._gated_step: bool = True
        # Opt-in integration guarantee: every producer reads a per-HookPoint
        # row table whose disabled marker (-1) gates eager and partial-graph
        # execution as well as toggled graphs.  The per-step spec set then
        # follows the toggle on every step.
        self._prefill_table_gate: bool = False

        # Hook selection preset name (e.g. "full", "hidden-states", "logits").
        # Set by the active adapter before hook installation.
        self._hook_selection: Optional[str] = None

        # warn_once tracking for Case B fallback
        self._warned_shapes: set = set()

    @property
    def effective_cap(self) -> int:
        """min(payload, staging): the drain's real per-flush-entry ceiling.

        The drain assembles each flush batch per WHOLE entry and breaks when
        the entry does not fit staging, so a tensor larger than staging that
        the safety net admits is never drained.  Computed on first use (the
        caps are engine-lifetime constants) and shared by every hook.
        """
        if self._effective_cap is None:
            self._effective_cap = effective_ring_bytes(
                self._ring_engine.payload_cap(),
                self._ring_engine.staging_cap())
        return self._effective_cap

    def set_step_context(
        self,
        model_id: str,
        req_ids: List[str],
        token_ranges: List[Tuple[int, int]],
        dim0_offsets: Optional[List[int]] = None,
        kv_offsets: Optional[List[int]] = None,
        tp_rank: int = 0,
        dp_rank: int = 0,
        ep_rank: int = 0,
        pp_rank: int = 0,
        flattened: bool = False,
        orig_positions: Optional[List[int]] = None,
        hook_rows: Optional[dict] = None,
        capture_lease: Any = None,
    ) -> None:
        """Called before each forward pass to provide per-step batch metadata.

        See the "two batch conventions" block at the top of this file for
        the ``batched`` / ``packed`` terminology.

        dim0_offsets: per-request offset in tensor dim 0.
            Batched: batch index (0, 1, 2, ...).  None = auto-generate range(len(req_ids)).
            Packed: token offset in the packed tensor
                (cumulative sum of scheduled tokens per request).
        kv_offsets: per-request kv-dimension start for attention hooks.
            Dynamic-cache batched: pad_len (real keys at the end, left-padded).
            Static-cache batched / packed: 0 (real keys at the start).
            None = auto-generate zeros.
        flattened: False = batched [batch, q_len, ...], True = packed [total_tokens, ...].
        orig_positions: each request's index in the step's UNFILTERED
            request list, when the integration filtered the lists.
            Position-indexed hooks (final_logits) select rows by it.
            None = unfiltered.
        hook_rows: per-HookPoint request-row plans (``dmi.hook_rows``)
            keyed by ``(hook_type, layer_no)``.  A hook with a plan
            publishes ``row_count`` rows and its own request layout; others
            use the step layout.
        capture_lease: an integration-defined ``CaptureLease`` delivered
            with every slice or batch of this step; it is handed to the
            next metadata publication only.
        """
        self._current_model_id = model_id
        self._current_tp_rank = tp_rank
        self._current_dp_rank = dp_rank
        self._current_ep_rank = ep_rank
        self._current_pp_rank = pp_rank
        self._current_flattened = flattened
        self._current_req_ids = req_ids
        self._current_token_ranges = token_ranges
        self._current_dim0_offsets = (
            dim0_offsets if dim0_offsets is not None
            else list(range(len(req_ids)))
        )
        self._current_kv_offsets = (
            kv_offsets if kv_offsets is not None
            else [0] * len(req_ids)
        )
        self._current_orig_positions = orig_positions
        self._current_hook_rows = hook_rows
        self._current_capture_lease = capture_lease

    def set_model_cfg(self, cfg: ModelShapeConfig) -> None:
        """Set the model shape config for analytical shape computation."""
        self._model_cfg = cfg

    # ------------------------------------------------------------------
    # Runtime node toggling (see dmi.node_toggle)

    @property
    def effective_specs(self) -> "List[HookSpec]":
        """The specs that fire on a gated step: the enabled-and-captured
        subset while the toggle gate is active, else every active spec."""
        toggle = getattr(self, "_toggle", None)
        if (toggle is not None and toggle.gate_active
                and toggle.effective_enabled_specs is not None):
            return toggle.effective_enabled_specs
        return self._active_specs

    def specs_for_step(self) -> "List[HookSpec]":
        """The spec set that drives capacity reservation and metadata
        publication THIS step: ``effective_specs`` on a gated step, the full
        active set on an ungated (eager or prefill) step.  Identical when the
        toggle is inactive."""
        if (getattr(self, "_gated_step", True)
                or getattr(self, "_prefill_table_gate", False)):
            return self.effective_specs
        return self._active_specs

    def set_gated_step(self, gated: bool) -> None:
        """Declare whether this step replays a toggled graph.

        Integrations call this before planning each step: True when the
        step's producers run inside a toggle-managed graph (the enabled
        subset fires), False on an eager or partial-graph step (the full
        active set fires)."""
        self._gated_step = bool(gated)

    def set_prefill_table_gate(self, enabled: bool) -> None:
        """Declare (or withdraw) the per-HookPoint table-gate guarantee.

        An integration enables this only after every installed producer
        reads its own row table (``dmi.hook_rows.configure_hook_gather``):
        a disabled table row (``-1``) then gates eager and partial-graph
        producers too, so the per-step spec set follows the toggle on every
        step."""
        self._prefill_table_gate = bool(enabled)

    def gated_step_requires_registry(self) -> bool:
        """True when this step's producers must all be toggle-managed, i.e.
        a graph excluded from the registry must not replay.  With the
        per-HookPoint table gate armed, the -1 table rows gate such graphs'
        producers, so they may replay on any step."""
        return (bool(getattr(self, "_gated_step", True))
                and not getattr(self, "_prefill_table_gate", False))

    def _toggle_ctrl(self) -> "NodeToggleController":
        if self._toggle is None:
            from ..node_toggle import NodeToggleController
            self._toggle = NodeToggleController(self._ring_engine, self)
        return self._toggle

    @property
    def toggle_gate_active(self) -> bool:
        toggle = getattr(self, "_toggle", None)
        return toggle is not None and toggle.gate_active

    @property
    def toggle_lazy_active(self) -> bool:
        toggle = getattr(self, "_toggle", None)
        return toggle is not None and toggle.lazy_active

    def set_active_hooks(self, enabled: "Iterable[Tuple[int, int]]") -> None:
        """Eager node-toggle reconfiguration (quiescent points only).  See
        ``NodeToggleController.set_active_hooks``."""
        self._toggle_ctrl().set_active_hooks(enabled)

    def set_active_hooks_lazy(self, enabled: "Iterable[Tuple[int, int]]") -> None:
        """Lazy node-toggle reconfiguration (device apply deferred per
        graph).  See ``NodeToggleController.set_active_hooks_lazy``."""
        self._toggle_ctrl().set_active_hooks_lazy(enabled)

    def is_graph_ready(self, raw_graph: int) -> bool:
        return self._toggle_ctrl().is_graph_ready(raw_graph)

    def ensure_graph_current(self, raw_graph: int) -> int:
        return self._toggle_ctrl().ensure_graph_current(raw_graph)

    def record_replay_event(self, raw_graph: int) -> int:
        return self._toggle_ctrl().record_replay_event(raw_graph)

    def clear_toggle(self) -> None:
        """Clear the registry and deactivate the host gate together."""
        self._toggle_ctrl().clear()

    def pre_push_all_metas(self, batch: int, q_len: int, kv_dim: int,
                           logits_to_keep: int = 0,
                           token_ids_dtype: Optional[torch.dtype] = None,
                           actual_q_len: Optional[int] = None) -> None:
        """Push C++ FIFO metadata for all active specs before orig_forward.

        Called in the same order as install_ring_hooks() so FIFO pop order
        in the drain thread matches ring arrival order.
        Requires _model_cfg to be set via set_model_cfg() or enable_ring_transport().

        When ``actual_q_len`` is set AND a spec has
        ``dim0_is_actual_tokens=True``, the meta's shape uses
        ``actual_q_len`` in place of ``q_len`` -- so the meta describes
        the unpadded data the producer will actually write under
        padding-strip mode.  Other specs and the no-strip case use
        ``q_len`` (today's behavior).
        """
        # The lease belongs to this submission, never to a later step.
        lease = getattr(self, "_current_capture_lease", None)
        self._current_capture_lease = None
        if self.null_offload:
            return  # kernel launches happen; metas are intentionally skipped
        if self._model_cfg is None or not self._active_specs:
            return
        if self._current_model_id is None:
            return
        if self._current_req_ids is None or self._current_token_ranges is None:
            return
        if self._current_dim0_offsets is None:
            return

        hook_types = []
        layer_nos = []
        shapes = []
        dtypes = []
        flags = []
        # The per-step spec set: the metadata published here, the device
        # node state and the capacity reservation stay in lockstep.
        hook_rows = getattr(self, "_current_hook_rows", None) or {}
        for spec in self.specs_for_step():
            spec_q_len = (actual_q_len if actual_q_len is not None
                          and spec.dim0_is_actual_tokens
                          else q_len)
            rows = hook_rows.get((spec.hook_type, spec.layer_no))
            if rows is not None:
                spec_q_len = rows.row_count
            shape = compute_hook_shape(
                spec.hook_type, self._model_cfg, batch, spec_q_len, kv_dim,
                logits_to_keep=logits_to_keep,
            )
            if not shape:
                continue
            if spec.dtype is not None:
                dtype = spec.dtype
            elif spec.hook_type == HOOK_TYPE_TOKEN_IDS and token_ids_dtype is not None:
                dtype = token_ids_dtype
            else:
                dtype = self._model_cfg.dtype
            hook_types.append(spec.hook_type)
            layer_nos.append(spec.layer_no)
            shapes.append(shape)
            dtypes.append(dtype)
            flags.append(1 if spec.allow_token_cnt_mismatch else 0)

        if hook_types:
            extra = {}
            if lease is not None:
                extra["capture_lease"] = lease
            orig_positions = getattr(self, "_current_orig_positions", None)
            if orig_positions is not None:
                extra["orig_positions"] = list(orig_positions)
            if hook_rows:
                extra["hook_requests"] = self._hook_request_layouts(
                    hook_types, layer_nos, hook_rows)
            # One submission keeps one step context for the whole forward.
            self._ring_engine.push_all_metas(
                hook_types, layer_nos, shapes, dtypes, flags,
                self._current_model_id,
                self._current_tp_rank,
                self._current_dp_rank,
                self._current_ep_rank,
                self._current_pp_rank,
                self._current_flattened,
                list(self._current_req_ids),
                list(self._current_token_ranges),
                list(self._current_dim0_offsets),
                list(self._current_kv_offsets) if self._current_kv_offsets else [],
                **extra,
            )

    def _hook_request_layouts(self, hook_types, layer_nos, hook_rows):
        """Per-hook request layouts for push_all_metas, in metadata order.

        Equal plans (the same object) share one layout object, which the
        native side parses once per step.  Array-backed plans hand over
        int64 arrays instead of one Python tuple per row.
        """
        arrays = getattr(self, "_hook_request_arrays", None)
        if arrays is None:
            probe = getattr(self._ring_engine, "supports_hook_request_arrays", None)
            arrays = self._hook_request_arrays = bool(probe is not None and probe())
        layouts = []
        shared = {}
        for key in zip(hook_types, layer_nos):
            rows = hook_rows.get(key)
            if rows is None:
                layouts.append(None)
                continue
            identity = id(rows)
            if identity not in shared:
                build = getattr(rows, "layout_arrays" if arrays else "layout", None)
                shared[identity] = build() if build is not None else [
                    (rid, tr[0], tr[1], off, 0, pos)
                    for rid, tr, off, pos in zip(rows.req_ids, rows.token_ranges,
                                                 rows.offsets, rows.orig_positions)]
            layouts.append(shared[identity])
        return layouts

    def submit_cpu_direct(self, cpu_tensor: torch.Tensor,
                          hook_type: int, hook_id: int) -> None:
        """Submit a CPU-tensor to the drain -> p2p pipeline.

        Called from HookPoint.forward()'s safety-net branch when a single
        tensor exceeds ring capacity.  The tensor is already in pageable
        CPU memory; it bypasses the ring and staging entirely.
        """
        self._ring_engine.submit_cpu_direct(cpu_tensor)

    # ------------------------------------------------------------------
    # Opt-in generic-record path.  None of these methods is used by the
    # released inference adapters.

    def _record_payload_tensor(self) -> torch.Tensor:
        """Return the stable payload alias to the core ``RecordRuntime``."""

        return self._ring_payload

    def configure_record_schema(self, schema: Any) -> None:
        """Install the immutable schema used to encode Python descriptors."""

        if hasattr(self, "_record_schema"):
            raise RuntimeError("record schema is already configured")
        from .native import _load_extension

        compiled = _load_extension()._compile_record_schema(schema)
        self._record_schema = schema
        self._compiled_record_schema = compiled

    def _compile_record_layout(self, layout: str, varying: tuple[int, ...], payload: int) -> Any:
        from .native import _load_extension

        return _load_extension()._compile_record_layout(
            self._compiled_record_schema, layout, varying, payload,
        )

    def _bind_record_output_ids(self, output_ids: set[int]) -> None:
        """Check native record packets against this live set of bound ids."""

        from .native import _load_extension

        _load_extension()._bind_record_output_ids(self._compiled_record_schema, output_ids)

    def define_d2h_window_pattern(
        self,
        *,
        period: int,
        windows: Any,
        initial_counter: Optional[int] = None,
    ) -> bool:
        """Return whether a recurring-window pattern was accepted."""

        if self._d2h_window_marker is None:
            raise RuntimeError("recurring D2H windows are not enabled")
        accepted = bool(
            self._ring_engine.define_d2h_window_pattern(
                int(period), tuple(windows), initial_counter
            )
        )
        if accepted:
            self._d2h_window_pattern_defined = True
        return accepted

    def set_d2h_window_suspended(self, suspended: bool, *, timeout_s: float = 600.0) -> None:
        """Suspend without flushing; resume after checked D2H-only completion."""
        import math

        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("D2H policy timeout must be finite and positive")
        if self._d2h_window_marker is None:
            raise RuntimeError("recurring D2H windows are not enabled")
        completed = self._ring_engine.set_d2h_window_suspended(
            bool(suspended), max(1, math.ceil(timeout_s * 1000)))
        # A resume that timed out on the sink latched a capture failure;
        # the runtime's failure_policy decides whether the caller sees it.
        if (completed is False
                and self._ring_engine.capture_status()["failure_policy"] == "raise"):
            raise TimeoutError("timed out resuming recurring D2H windows")

    def advance_boundary(self) -> None:
        """Publish one ordered framework boundary."""

        if self._d2h_window_marker is None:
            raise RuntimeError("recurring D2H windows are not enabled")
        if not self._d2h_window_pattern_defined:
            raise RuntimeError("a D2H window pattern has not been defined")
        assert self._d2h_window_device_progress is not None
        assert self._d2h_window_cpu_visible_progress is not None
        self._d2h_window_marker(
            self._ring_payload,
            self._d2h_window_device_progress,
            self._d2h_window_cpu_visible_progress,
        )

    def reserve_and_submit_records(
        self, reservation_items: Any, descriptors: Any, *, submit_oversized: bool,
    ) -> int:
        return int(self._ring_engine.reserve_and_submit_records(
            reservation_items, descriptors, self._compiled_record_schema, submit_oversized,
        ))

    def begin_record_step(self) -> None:
        """Start a record step: a fresh stall budget for the next
        reservations (see RecordRuntime.begin_step)."""

        self._ring_engine.begin_record_step()

    def allow_flush_step(self) -> None:
        """Step-gated drain: grant the step's ring records to the drain
        (see RecordRuntime.allow_flush_step)."""

        self._ring_engine.allow_flush_step()

    def submit_record_cpu_direct(self, output: Any, entry: Any) -> None:
        """Materialize one oversized physical output and submit it directly."""

        cpu_tensor = self._record_cpu_tensor(output, entry)
        self._ring_engine.submit_record_cpu_direct(
            cpu_tensor,
            int(cpu_tensor.numel()) * int(cpu_tensor.element_size()),
        )

    def flush_records_and_wait(self, timeout_s: float) -> None:
        """Finish ring work and the configured sink durability boundary."""

        completed = self._ring_engine.flush_records_and_wait(float(timeout_s))
        if completed is False:
            raise TimeoutError("timed out waiting for durable record completion")

    @staticmethod
    def _record_cpu_tensor(output: Any, entry: Any) -> torch.Tensor:
        """Apply the selected producer transformation for CPU-direct fallback."""

        from ..hooks.record import TransportType

        source = output.tensor.detach().cpu().contiguous()
        transport_type = entry.transport_type
        if transport_type is TransportType.IDENTITY:
            return source

        byte_source = source.view(torch.uint8).reshape(-1)
        if transport_type is TransportType.PREFIX_STRIP:
            row_count = int(output.producer_meta[0].detach().cpu().item())
            row_bytes = int(entry.transport_args[0])
            nbytes = min(byte_source.numel(), max(0, row_count) * row_bytes)
            return byte_source[:nbytes].clone()

        if transport_type is TransportType.CHUNKED:
            counts = output.producer_meta[0].detach().cpu().reshape(-1)
            chunks = int(counts.numel())
            if chunks <= 0 or byte_source.numel() % chunks != 0:
                raise ValueError("CHUNKED CPU fallback requires equal input chunks")
            chunk_bytes = byte_source.numel() // chunks
            pieces = []
            for index, value in enumerate(counts.tolist()):
                count = max(0, min(chunk_bytes, int(value)))
                begin = index * chunk_bytes
                pieces.append(byte_source[begin : begin + count])
            return torch.cat(pieces).contiguous() if pieces else byte_source[:0].clone()

        if transport_type is TransportType.SEQ_PREFIX_PACK:
            if source.dim() < 2:
                raise ValueError("SEQ_PREFIX_PACK requires [S, B, ...] input")
            counts = output.producer_meta[0].detach().cpu().reshape(-1)
            if source.size(1) != counts.numel():
                raise ValueError("SEQ_PREFIX_PACK valid-count length mismatch")
            prefix = output.producer_meta[1].detach().cpu().reshape(-1)
            batch = int(counts.numel())
            if prefix.numel() != batch + 1:
                raise ValueError("SEQ_PREFIX_PACK prefix length must equal batch + 1")
            feature_bytes = int(entry.transport_args[0])
            physical_batch_bytes = batch * feature_bytes
            if (
                batch <= 0
                or feature_bytes <= 0
                or byte_source.numel() % physical_batch_bytes != 0
            ):
                raise ValueError("SEQ_PREFIX_PACK payload has incompatible feature bytes")
            max_rows = byte_source.numel() // feature_bytes
            total_rows = max(0, min(max_rows, int(prefix[-1].item())))
            prefix_values = [int(value) for value in prefix.tolist()]
            pieces = []
            for row in range(total_rows):
                sample = 0
                while sample + 1 < batch and row >= prefix_values[sample + 1]:
                    sample += 1
                sample_row = row - prefix_values[sample]
                source_row = sample_row * batch + sample
                begin = source_row * feature_bytes
                pieces.append(byte_source[begin : begin + feature_bytes])
            return (
                torch.cat(pieces).contiguous()
                if pieces
                else byte_source[:0].clone()
            )

        if transport_type is TransportType.SEGMENTED_PACK:
            starts = output.producer_meta[0].detach().cpu().reshape(-1)
            ends = output.producer_meta[1].detach().cpu().reshape(-1)
            if starts.numel() == 0 or starts.numel() != ends.numel():
                raise ValueError("SEGMENTED_PACK start/end length mismatch")
            feature_bytes = int(entry.transport_args[0])
            if feature_bytes <= 0 or byte_source.numel() % feature_bytes != 0:
                raise ValueError("SEGMENTED_PACK payload has incompatible feature bytes")
            input_rows = byte_source.numel() // feature_bytes
            pieces = []
            for start, end in zip(starts.tolist(), ends.tolist()):
                first_row = max(0, min(input_rows, int(start)))
                last_row = max(first_row, min(input_rows, int(end)))
                for source_row in range(first_row, last_row):
                    begin = source_row * feature_bytes
                    pieces.append(byte_source[begin : begin + feature_bytes])
                    if len(pieces) == input_rows:
                        break
                if len(pieces) == input_rows:
                    break
            return (
                torch.cat(pieces).contiguous()
                if pieces
                else byte_source[:0].clone()
            )

        raise ValueError(f"Unsupported transport type {transport_type!r}")



# ---------------------------------------------------------------------------
# Module-level transport management
# ---------------------------------------------------------------------------

def activate(transport: RingTransport) -> None:
    global _active_transport
    _active_transport = transport
    try:
        from . import native as _ne
        _ne.ring_set_active_engine(transport._ring_engine)
    except Exception:
        pass  # .so not built or binding unavailable; CUDA graph path skipped


def deactivate() -> None:
    global _active_transport
    transport = _active_transport
    _active_transport = None
    if transport is not None:
        # A node-toggle capture window must not keep the engine alive, and
        # tearing the transport down ends its engine's monitoring session
        # (restoring torch.cuda.CUDAGraph once no session remains).
        from .. import node_toggle
        engine = getattr(transport, "_ring_engine", None)
        node_toggle._forget_window(engine)
        node_toggle.end_session(engine)
    try:
        from . import native as _ne
        _ne.ring_clear_active_engine()
    except Exception:
        pass


def get_active() -> Optional[RingTransport]:
    return _active_transport
