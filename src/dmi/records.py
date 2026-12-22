"""Integration-defined record formats and the opt-in record runtime."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import prod
import re
from typing import Any, Generic, Protocol, Sequence, TypeVar, runtime_checkable

import torch

from .adapters.base import StepReservation
from .hooks import point as _hook_point
from .hooks.record import (
    HookOutput,
    HookPointV1,
    HookRuntime,
    OutputStorage,
    TransportType,
)
from .hooks.producer_plan import ProducerPlan, ProducerPlanEntry, _align_up


MetadataT = TypeVar("MetadataT")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DYNAMIC_OUTPUT_ID_BASE = 1 << 16


class RecordCellType(str, Enum):
    """Cell types supported by the schema-driven record sink."""

    STRING = "string"
    INT32 = "int32"
    INT64 = "int64"
    FLOAT64 = "float64"
    INT64_ARRAY = "int64_array"
    TENSOR = "tensor"


@dataclass(frozen=True, slots=True)
class RecordColumn:
    """One logical record column.

    A tensor column expands to explicit dtype, shape, and bytes columns in the
    physical table.  Non-tensor columns use only ``name``.
    """

    name: str
    type: RecordCellType
    dtype_column: str | None = None
    shape_column: str | None = None
    bytes_column: str | None = None

    def __post_init__(self) -> None:
        _require_identifier(self.name, "column name")
        if not isinstance(self.type, RecordCellType):
            raise TypeError("RecordColumn.type must be a RecordCellType")
        tensor_names = (self.dtype_column, self.shape_column, self.bytes_column)
        if self.type is RecordCellType.TENSOR:
            if any(name is None for name in tensor_names):
                raise ValueError(
                    "TENSOR columns require dtype_column, shape_column, and "
                    "bytes_column"
                )
            for name in tensor_names:
                _require_identifier(str(name), "tensor physical column name")
            if len(set(tensor_names)) != 3:
                raise ValueError("tensor physical column names must be distinct")
        elif any(name is not None for name in tensor_names):
            raise ValueError("physical tensor columns are valid only for TENSOR")


@dataclass(frozen=True, slots=True)
class RecordLayout:
    """One named table layout accepted by a record schema."""

    name: str
    table: str
    columns: tuple[RecordColumn, ...]
    primary_key: tuple[str, ...] = ()
    order_by: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_identifier(self.name, "layout name")
        _require_table_identifier(self.table)
        object.__setattr__(self, "columns", tuple(self.columns))
        object.__setattr__(self, "primary_key", tuple(self.primary_key))
        object.__setattr__(self, "order_by", tuple(self.order_by))
        if not self.columns:
            raise ValueError("RecordLayout requires at least one column")
        if not all(isinstance(column, RecordColumn) for column in self.columns):
            raise TypeError("RecordLayout.columns must contain RecordColumn values")
        if not self.primary_key:
            raise ValueError("RecordLayout.primary_key must not be empty")
        if not self.order_by:
            raise ValueError("RecordLayout.order_by must not be empty")
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("RecordLayout column names must be unique")
        physical_names: set[str] = set()
        for column in self.columns:
            names_for_column = (
                (
                    str(column.dtype_column),
                    str(column.shape_column),
                    str(column.bytes_column),
                )
                if column.type is RecordCellType.TENSOR
                else (column.name,)
            )
            for physical_name in names_for_column:
                if physical_name in physical_names:
                    raise ValueError(
                        "RecordLayout physical column names must be unique"
                    )
                physical_names.add(physical_name)
        keyable = {
            column.name
            for column in self.columns
            if column.type is not RecordCellType.TENSOR
        }
        for key in (*self.primary_key, *self.order_by):
            if key not in keyable:
                raise ValueError(
                    f"record key {key!r} must name a non-tensor logical column"
                )


@dataclass(frozen=True, slots=True)
class RecordSchema:
    """Immutable set of layouts copied into a schema-driven sink."""

    layouts: tuple[RecordLayout, ...]
    index_granularity: int = 8192

    def __post_init__(self) -> None:
        object.__setattr__(self, "layouts", tuple(self.layouts))
        if not self.layouts:
            raise ValueError("RecordSchema requires at least one layout")
        if not all(isinstance(layout, RecordLayout) for layout in self.layouts):
            raise TypeError("RecordSchema.layouts must contain RecordLayout values")
        if self.index_granularity <= 0:
            raise ValueError("index_granularity must be positive")
        layout_names = [layout.name for layout in self.layouts]
        table_names = [layout.table for layout in self.layouts]
        if len(layout_names) != len(set(layout_names)):
            raise ValueError("RecordSchema layout names must be unique")
        if len(table_names) != len(set(table_names)):
            raise ValueError("RecordSchema table names must be unique")

    def layout(self, name: str) -> RecordLayout:
        for layout in self.layouts:
            if layout.name == name:
                return layout
        raise KeyError(f"record layout {name!r} is not declared by this schema")


@dataclass(frozen=True, slots=True)
class PayloadSlice:
    """Materialize one cell from a byte range of the associated payload."""

    offset_bytes: int = 0
    nbytes: int | None = None
    storage: OutputStorage = OutputStorage.TENSOR
    dtype: torch.dtype | None = None
    shape: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.offset_bytes < 0:
            raise ValueError("PayloadSlice.offset_bytes must be non-negative")
        if self.nbytes is not None and self.nbytes < 0:
            raise ValueError("PayloadSlice.nbytes must be non-negative")
        object.__setattr__(self, "shape", tuple(int(dim) for dim in self.shape))
        if self.dtype is None:
            raise ValueError("PayloadSlice requires dtype")
        if not isinstance(self.storage, OutputStorage):
            raise TypeError("PayloadSlice.storage must be an OutputStorage")
        if self.storage is OutputStorage.TENSOR:
            if sum(dim == -1 for dim in self.shape) > 1 or any(
                dim < -1 for dim in self.shape
            ):
                raise ValueError("PayloadSlice.shape supports at most one -1")
        elif self.shape:
            raise ValueError("scalar PayloadSlice must not declare a shape")


RecordCell = str | int | float | tuple[int, ...] | PayloadSlice


@dataclass(frozen=True, slots=True)
class RecordDescriptor:
    """Pre-encoded rows associated with one FIFO payload or host record."""

    layout: str
    rows: tuple[tuple[RecordCell, ...], ...]
    output_id: int | None = None

    def __post_init__(self) -> None:
        if not self.layout:
            raise ValueError("RecordDescriptor.layout must not be empty")
        object.__setattr__(
            self,
            "rows",
            tuple(tuple(row) for row in self.rows),
        )
        if self.output_id is not None and self.output_id < 0:
            raise ValueError("RecordDescriptor.output_id must be non-negative")

    @property
    def has_payload(self) -> bool:
        return any(
            isinstance(cell, PayloadSlice)
            for row in self.rows
            for cell in row
        )


@runtime_checkable
class RecordFormat(Protocol[MetadataT]):
    """Integration-owned conversion from semantic metadata to encoded rows."""

    @property
    def schema(self) -> RecordSchema:
        """Schema containing every layout returned by :meth:`encode`."""

    def encode(
        self,
        metadata: MetadataT,
        entry: ProducerPlanEntry,
    ) -> RecordDescriptor:
        """Encode one metadata object before its producer is launched."""


class RecordRuntime(Generic[MetadataT]):
    """Non-owning facade over one ring's opt-in encoded-record path."""

    def __init__(self, transport: Any, record_format: RecordFormat[MetadataT]) -> None:
        if not isinstance(record_format, RecordFormat):
            raise TypeError("record_format must implement RecordFormat")
        if not isinstance(record_format.schema, RecordSchema):
            raise TypeError("record_format.schema must be a RecordSchema")
        self._transport = transport
        self._format = record_format
        self._transport.configure_record_schema(record_format.schema)
        self._combined_submit = transport.reserve_and_submit_records
        bind_encoder = getattr(record_format, "_bind_native_encoder", None)
        self._native_encode = bind_encoder(transport) if bind_encoder is not None else None
        # Optional: undoes a format's per-descriptor bookkeeping for a
        # descriptor that was encoded but not scheduled.
        self._discard_encoded = getattr(record_format, "_discard_encoded", None)
        self._next_output_id = _DYNAMIC_OUTPUT_ID_BASE
        self._output_name_to_id: dict[str, int] = {}
        self._output_specs_by_name: dict[str, Any] = {}
        self._bound_output_ids: set[int] = set()
        if self._native_encode is not None:
            # Native packets skip _encode; the transport checks them against
            # this set and their reservation item's entry before reserving.
            transport._bind_record_output_ids(self._bound_output_ids)
        self._bound_hooks: set[int] = set()
        self._device_gated_output_ids: set[int] = set()

    def define_d2h_window_pattern(
        self,
        *,
        period: int,
        windows: Sequence[tuple[int, int]],
        initial_counter: int | None = None,
    ) -> bool:
        """Return whether a recurring contention-friendly pattern was accepted."""

        return self._transport.define_d2h_window_pattern(
            period=period,
            windows=windows,
            initial_counter=initial_counter,
        )

    def set_d2h_window_suspended(self, suspended: bool, *, timeout_s: float = 600.0) -> None:
        """Temporarily use window fallback without discarding learned grants.

        Entry does not flush. Return waits for producers and D2H, not storage.
        Call outside graph capture on the stream ordering the producer prefix.
        A resume that times out because the sink is slow is a capture
        failure: ``TimeoutError`` under ``failure_policy="raise"``; under
        ``"disable_capture"`` it returns and windows stay suspended.
        """
        self._transport.set_d2h_window_suspended(suspended, timeout_s=timeout_s)

    def advance_boundary(self) -> None:
        """Publish one ordered boundary for the active D2H pattern."""

        self._transport.advance_boundary()

    def bind_hook(
        self,
        hook: HookPointV1,
        *,
        hook_runtime: HookRuntime,
        gate_tensor: torch.Tensor | None = None,
        gate_value: int = 0,
    ) -> None:
        """Register outputs and bind one hook to this runtime."""

        if not isinstance(hook, HookPointV1):
            raise TypeError("hook must be a HookPointV1")
        if not isinstance(hook_runtime, HookRuntime):
            raise TypeError("hook_runtime must implement HookRuntime")
        if id(hook) in self._bound_hooks:
            raise RuntimeError("HookPointV1 is already bound to this runtime")
        if gate_tensor is not None and not getattr(
            self._format, "supports_device_gate", True
        ):
            raise ValueError(
                f"{type(self._format).__name__} does not support device-gated outputs"
            )
        spec = hook.spec
        if spec is None:
            raise RuntimeError("HookPointV1 must have a HookSpecV1 before binding")
        for output in spec.outputs:
            existing = self._output_specs_by_name.get(output.name)
            if existing is not None and existing != output:
                raise ValueError(
                    f"output name {output.name!r} is already bound with a "
                    "different TransportSpec"
                )
        next_output_id = self._next_output_id
        new_ids: dict[str, int] = {}
        output_ids_list = []
        for output in spec.outputs:
            output_id = self._output_name_to_id.get(output.name)
            if output_id is None:
                output_id = next_output_id
                next_output_id += 1
                new_ids[output.name] = output_id
            output_ids_list.append(output_id)
        output_ids = tuple(output_ids_list)
        hook._bind_record_runtime(
            output_ids=output_ids,
            ring_payload=self._transport._record_payload_tensor(),
            hook_runtime=hook_runtime,
            gate_tensor=gate_tensor,
            gate_value=gate_value,
        )
        self._next_output_id = next_output_id
        for output in spec.outputs:
            if output.name in new_ids:
                self._output_name_to_id[output.name] = new_ids[output.name]
                self._output_specs_by_name[output.name] = output
        self._bound_output_ids.update(output_ids)
        if gate_tensor is not None:
            self._device_gated_output_ids.update(output_ids)
        self._bound_hooks.add(id(hook))

    def begin_step(self) -> None:
        """Mark the start of one model step.

        The record reservations after this call share one fresh
        ``step_stall_budget_ms`` (see ``create_record_runtime``), and a
        step skipped because the previous budget ran out ends here. Call it
        once per model step, before the step's first ``emit_output`` or
        ``prepare_replay``: with a budget, a reservation before the first
        call is refused. The runtime cannot find step boundaries itself --
        eager hooks reserve once per output, output ids repeat within a
        step, and a CUDA-graph step replays one plan or, with piecewise
        graphs, several.

        Under ``failure_policy="raise"`` it raises a failure latched during
        the previous step, including a spent stall budget, so the error
        surfaces here, outside the forward.
        """

        self._transport.begin_record_step()

    def allow_flush_step(self) -> None:
        """Close one model step for a ``drain_policy="step_gated"`` ring.

        Call it once per model step on the producing thread, after the
        step's records are emitted (their producers enqueued). The drain may
        then flush every ring record reserved since the previous call, once
        the GPU passes an event recorded now on the current stream; it never
        flushes on its own. A step with no ring records (none emitted, or
        only oversized records, which bypass the ring) records no event.
        Non-blocking. A call that raises because its event cannot be
        created or recorded grants nothing: its records stay pending, and
        calling it again grants them. Beginning the next step while this
        step's ring records are still ungranted raises. Records reserved
        before capture was disabled are still granted: disabling stops new
        reservations only.
        """

        self._transport.allow_flush_step()

    def emit_output(
        self,
        entry: ProducerPlanEntry,
        metadata: MetadataT,
        output: HookOutput,
        *,
        reservation_bytes: int | None = None,
    ) -> StepReservation:
        """Reserve, publish a descriptor, and prepare one eager producer.

        For an oversized entry the transport has already flushed older work;
        this method publishes the descriptor and completes the matching
        CPU-direct submission.  The hook therefore skips its producer launch.
        """

        if self._transport.null_offload:
            return StepReservation.SKIPPED
        self._validate_entry_output(entry, output)
        return self._emit_output_impl(entry, metadata, output, reservation_bytes)

    def _emit_prepared_output(
        self,
        entry: ProducerPlanEntry,
        metadata: MetadataT,
        output: HookOutput,
        *,
        reservation_bytes: int,
    ) -> StepReservation:
        """Integration-owned eager entry built from this same output tensor."""

        if self._transport.null_offload:
            return StepReservation.SKIPPED
        if _hook_point._MONITORING_DEBUG:
            self._validate_entry_output(entry, output)
        return self._emit_output_impl(entry, metadata, output, reservation_bytes)

    def _emit_output_impl(
        self,
        entry: ProducerPlanEntry,
        metadata: MetadataT,
        output: HookOutput,
        reservation_bytes: int | None,
    ) -> StepReservation:
        descriptor = self._encode_submission(metadata, entry)
        try:
            reservation = self._submit_records(
                (entry,), (descriptor,),
                None if reservation_bytes is None else (reservation_bytes,),
                submit_oversized=True,
            )
        except Exception:
            self._discard((metadata,), (descriptor,))
            raise
        if reservation is StepReservation.OVERSIZED:
            self._transport.submit_record_cpu_direct(output, entry)
        return reservation

    def prepare_replay(
        self,
        plan: ProducerPlan,
        metadata: Sequence[MetadataT],
        *,
        reservation_bytes: Sequence[int] | None = None,
    ) -> StepReservation:
        """Bind fresh descriptors to a captured physical plan and reserve it."""

        if not isinstance(plan, ProducerPlan):
            raise TypeError("plan must be a ProducerPlan")
        metadata_items = tuple(metadata)
        if len(metadata_items) != len(plan.entries):
            raise ValueError(
                "replay metadata count must match producer plan entries: "
                f"expected {len(plan.entries)}, got {len(metadata_items)}"
            )
        if not plan.entries:
            return StepReservation.SKIPPED
        if self._transport.null_offload:
            return StepReservation.SKIPPED
        descriptors = []
        try:
            for item, entry in zip(metadata_items, plan.entries):
                descriptors.append(self._encode_submission(item, entry))
            reservation = self._submit_records(
                plan.entries, tuple(descriptors), reservation_bytes, submit_oversized=False,
            )
        except Exception:
            self._discard(metadata_items, descriptors)
            raise
        if reservation is StepReservation.OVERSIZED:
            # Nothing was published for an oversized replay.
            self._discard(metadata_items, descriptors)
        return reservation

    def _discard(self, metadata: Sequence[MetadataT], descriptors: Sequence[Any]) -> None:
        if self._discard_encoded is not None:
            for item, descriptor in zip(metadata, descriptors):
                self._discard_encoded(item, descriptor)

    def _encode_submission(self, metadata: MetadataT, entry: ProducerPlanEntry) -> Any:
        if self._native_encode is not None and not _hook_point._MONITORING_DEBUG:
            return self._native_encode(metadata, entry)
        return self._encode(metadata, entry)

    def _submit_records(self, entries, descriptors, reservation_bytes, *, submit_oversized):
        items = self._reservation_items(entries, reservation_bytes)
        if reservation_bytes is not None:
            # _encode checked Python descriptors against the entry's bound;
            # native packets are checked against the resolved bytes natively.
            for descriptor, (size, _, entry) in zip(descriptors, items):
                if size < entry.reservation_upper_bytes and isinstance(
                        descriptor, RecordDescriptor):
                    self._validate_resolved_slices(descriptor, size)
        return StepReservation(self._combined_submit(
            items, descriptors, submit_oversized=submit_oversized,
        ))

    def _reservation_items(
        self,
        entries: Sequence[ProducerPlanEntry],
        reservation_bytes: Sequence[int] | None = None,
    ) -> tuple[tuple[int, bool, ProducerPlanEntry], ...]:
        if reservation_bytes is not None:
            if len(entries) != len(reservation_bytes):
                raise ValueError("resolved reservation count must match producer entries")
            for entry, size in zip(entries, reservation_bytes):
                if not isinstance(size, int) or isinstance(size, bool):
                    raise TypeError("resolved reservation bytes must be Python integers")
                if size < 0 or size != _align_up(size):
                    raise ValueError("resolved reservation bytes must be non-negative and aligned")
                if size > entry.aligned_reservation_bytes:
                    raise ValueError("resolved reservation exceeds producer input bound")
                if entry.transport_type is TransportType.IDENTITY and size < _align_up(
                    prod(entry.input_shape) * entry.element_size
                ):
                    raise ValueError("IDENTITY reservation cannot be smaller than actual bytes")
            return tuple(
                (size, self._needs_reclaim(entry, size), entry)
                for entry, size in zip(entries, reservation_bytes)
            )
        return tuple(
            (entry.aligned_reservation_bytes, self._needs_reclaim(entry), entry)
            for entry in entries
        )

    def _needs_reclaim(
        self, entry: ProducerPlanEntry, reservation_bytes: int | None = None,
    ) -> bool:
        tensor_bytes = prod(entry.input_shape) * entry.element_size
        tensor_aligned_bytes = _align_up(tensor_bytes)
        return not (
            entry.transport_type is TransportType.IDENTITY
            and entry.output_id not in self._device_gated_output_ids
            and (entry.aligned_reservation_bytes if reservation_bytes is None
                 else reservation_bytes) == tensor_aligned_bytes
        )

    def _encode(
        self,
        metadata: MetadataT,
        entry: ProducerPlanEntry,
    ) -> RecordDescriptor:
        if entry.output_id not in self._bound_output_ids:
            raise ValueError(
                f"producer output_id {entry.output_id} is not bound to this runtime"
            )
        descriptor = self._format.encode(metadata, entry)
        try:
            self._validate_descriptor(descriptor, expected_output_id=entry.output_id)
            if descriptor.rows and not descriptor.has_payload:
                raise ValueError("producer RecordDescriptor must contain a PayloadSlice")
            self._validate_payload_slices(descriptor, entry)
        except Exception:
            self._discard((metadata,), (descriptor,))
            raise
        return descriptor

    def _validate_descriptor(
        self,
        descriptor: RecordDescriptor,
        *,
        expected_output_id: int | None,
    ) -> None:
        if not isinstance(descriptor, RecordDescriptor):
            raise TypeError("RecordFormat.encode must return a RecordDescriptor")
        if descriptor.output_id != expected_output_id:
            raise ValueError(
                "RecordDescriptor.output_id does not match its producer: "
                f"expected {expected_output_id!r}, got {descriptor.output_id!r}"
            )
        layout = self._format.schema.layout(descriptor.layout)
        for row_index, row in enumerate(descriptor.rows):
            if len(row) != len(layout.columns):
                raise ValueError(
                    f"record row {row_index} has {len(row)} cells; "
                    f"layout {layout.name!r} requires {len(layout.columns)}"
                )
            for column, value in zip(layout.columns, row):
                _validate_cell(column, value)

    @staticmethod
    def _validate_entry_output(
        entry: ProducerPlanEntry,
        output: HookOutput,
    ) -> None:
        tensor = output.tensor
        if tensor.dtype != entry.dtype:
            raise ValueError(
                f"producer dtype changed: expected {entry.dtype}, got {tensor.dtype}"
            )
        shape = tuple(int(dim) for dim in tensor.shape)
        if shape != entry.input_shape:
            raise ValueError(
                f"producer input shape changed: expected {entry.input_shape}, got {shape}"
            )

    @staticmethod
    def _validate_payload_slices(
        descriptor: RecordDescriptor,
        entry: ProducerPlanEntry,
    ) -> None:
        slices = [
            cell
            for row in descriptor.rows
            for cell in row
            if isinstance(cell, PayloadSlice)
        ]
        if sum(payload.nbytes is None for payload in slices) > 1:
            raise ValueError(
                "at most one PayloadSlice may consume the remaining actual payload"
            )
        for payload in slices:
            if payload.storage is not entry.storage:
                raise ValueError(
                    "PayloadSlice storage does not match its producer plan entry"
                )
            if payload.dtype != entry.dtype:
                raise ValueError(
                    f"PayloadSlice dtype changed: expected {entry.dtype}, "
                    f"got {payload.dtype}"
                )
            end = (
                None
                if payload.nbytes is None
                else payload.offset_bytes + payload.nbytes
            )
            if payload.offset_bytes > entry.reservation_upper_bytes or (
                end is not None and end > entry.reservation_upper_bytes
            ):
                raise ValueError("PayloadSlice exceeds producer reservation bound")

    @staticmethod
    def _validate_resolved_slices(
        descriptor: RecordDescriptor,
        reservation_bytes: int,
    ) -> None:
        # A resolved reservation may be smaller than the entry's bound. Only
        # host-side sizes are compared: a device row count that differs from
        # the counts the slices were built from, or a slice ending in the
        # reservation's alignment padding, is not caught here.
        for row in descriptor.rows:
            for payload in row:
                if not isinstance(payload, PayloadSlice):
                    continue
                if payload.offset_bytes > reservation_bytes or (
                    payload.nbytes is not None
                    and payload.offset_bytes + payload.nbytes > reservation_bytes
                ):
                    raise ValueError("PayloadSlice exceeds producer reservation bound")


def _require_identifier(value: str, label: str) -> None:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"invalid {label}: {value!r}")


def _require_table_identifier(value: str) -> None:
    if not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"invalid table identifier: {value!r}")


def _validate_cell(column: RecordColumn, value: RecordCell) -> None:
    cell_type = column.type
    if cell_type is RecordCellType.STRING:
        valid = isinstance(value, str)
    elif cell_type is RecordCellType.INT32:
        valid = (
            isinstance(value, int)
            and not isinstance(value, bool)
            and -(1 << 31) <= value < (1 << 31)
        )
    elif cell_type is RecordCellType.INT64:
        valid = (
            (
                isinstance(value, int)
                and not isinstance(value, bool)
                and -(1 << 63) <= value < (1 << 63)
            )
            or (
                isinstance(value, PayloadSlice)
                and value.storage is OutputStorage.SCALAR_INT
            )
        )
    elif cell_type is RecordCellType.FLOAT64:
        valid = (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
        ) or (
            isinstance(value, PayloadSlice)
            and value.storage is OutputStorage.SCALAR_FLOAT
        )
    elif cell_type is RecordCellType.INT64_ARRAY:
        valid = isinstance(value, tuple) and all(
            isinstance(item, int)
            and not isinstance(item, bool)
            and -(1 << 63) <= item < (1 << 63)
            for item in value
        )
    else:
        valid = (
            isinstance(value, PayloadSlice)
            and value.storage is OutputStorage.TENSOR
        )
    if not valid:
        raise TypeError(
            f"column {column.name!r} requires {cell_type.value}, "
            f"got {type(value).__name__}"
        )


__all__ = [
    "PayloadSlice",
    "RecordCell",
    "RecordCellType",
    "RecordColumn",
    "RecordDescriptor",
    "RecordFormat",
    "RecordLayout",
    "RecordRuntime",
    "RecordSchema",
]
