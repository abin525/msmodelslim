#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
Turn a model's **native** ``forward`` into a *pausable* inference process.

Motivation
----------
``PipelineInterface.generate_model_forward`` must return a
``Generator[ProcessRequest, Any, None]`` that walks the model block by block so
that a calibration processor can observe (and replace) each block's output.

Hand-writing such a generator is error prone: you end up re-implementing the
model's inter-block logic (rotary embeddings, attention masks, multi-modal
feature fusion, deepstack injection, ...). :class:`PausableForward` avoids this
by running the model's *own* ``forward`` on a background thread and pausing it,
via forward pre-hooks, right before each block of interest executes.

Control flow (single calibration sample)::

    gen = pausable_forward(model, forward_kwargs={"input_ids": ...}, pause_at=DecoderLayer)
    req = next(gen)                 # worker paused before block; req has live args
    out = run_processors(req)       # main thread calibrates the block
    req = gen.send(out)             # inject `out` as the block output, resume

When ``send(out)`` is called the paused block's ``forward`` is short-circuited to
return ``out`` (aligned to the block's device/dtype). Because the *native*
forward continues afterwards, the next block receives ``out`` through the real
model code path -- exactly as it would during ordinary inference.

Residency contract
-------------------
The whole ``forward`` runs in one shot, so **every block matched by ``pause_at``
must already exist in the module tree when the generator starts** (a *growing*
``ModuleList`` cannot be iterated -- ``append`` mid-forward raises
``RuntimeError: dictionary changed size during iteration``).

Lazy, memory-efficient loading is still possible with the *placeholder + in
place* pattern: build the full-size ``ModuleList`` up front with cheap ``meta``
placeholders (stable size), then materialise each block's weights **in place**
right before it is processed via the ``on_pause`` callback, and offload it again
afterwards. Because ``send()`` short-circuits the block's ``forward``, the worker
never executes the block's weights -- they only need to be real while the
processor calibrates the block on the main thread.
"""
from __future__ import annotations

import queue
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from fnmatch import fnmatchcase
from typing import Any, Callable, Dict, Generator, Iterator, List, Optional, Sequence, Set, Tuple, Type, Union

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from msmodelslim.core.base.protocol import ProcessRequest
from msmodelslim.utils.exception import InvalidModelError, ModelslimTimeoutError
from msmodelslim.utils.logging import get_logger

_SENTINEL = object()
_NO_SKIP = object()
_FORWARD_PATCH_STATE = "_pausable_forward_patch_state"
_PATCH_LOCK = threading.RLock()
_PAUSE_IDENTITY: ContextVar[Tuple[str, str]] = ContextVar(
    "pausable_forward_identity",
    default=("", ""),
)
# String specs prefixed with this target a module's class name; otherwise the
# string targets the module's qualified path. Module paths join Python
# identifiers with ".", so a ":" can never appear in a path -> unambiguous.
_CLASS_PREFIX = "class:"


class _StopForward(Exception):
    """Raised inside the worker to unwind the native forward when we stop early.

    Once the consumer stops pulling blocks (generator closed / all needed blocks
    seen), there is no point running the model tail (final norm / lm_head): it
    wastes compute and may hit dtype/device mismatches now that layers have been
    offloaded. We unwind the paused worker cleanly instead of resuming it.
    """
# Skip values are stored per worker-thread so several generators (one per calib
# sample) can drive the same modules concurrently without clobbering each other.
_SKIP_LOCAL = threading.local()


@dataclass
class _ForwardPatchState:
    original: Callable[..., Any]
    owners: Set[int] = field(default_factory=set)

# A pause target, one of:
#   * an ``nn.Module`` subclass -- matched by ``isinstance`` (covers subclasses);
#   * a ``"class:<glob>"`` string -- glob-matched against the module *class name*
#     (e.g. ``"class:*DecoderLayer"``);
#   * any other string -- glob-matched against the module's *qualified path*
#     (e.g. ``"visual"``, ``"language_model.layers.*"``, ``"*.mlp"``).
# Glob patterns use ``fnmatch`` semantics (``*`` ``?`` ``[seq]``); ``*`` spans
# dots, so ``"language_model.layers.*"`` also matches deeper submodules.
PauseSpec = Union[Type[nn.Module], str]


class ForwardDecision(Enum):
    """Explicit control decision returned to a paused native forward."""

    CONTINUE = "continue"


CONTINUE_FORWARD = ForwardDecision.CONTINUE


@contextmanager
def pausable_forward_identity(run_id: str, sample_id: str) -> Iterator[None]:
    """Bind runner-owned identity while an adapter constructs/advances its generator."""
    token = _PAUSE_IDENTITY.set((run_id, sample_id))
    try:
        yield
    finally:
        _PAUSE_IDENTITY.reset(token)


@dataclass
class PauseCapture:
    """Live inputs captured at a pause point (before the block runs)."""
    block_name: str
    module: nn.Module
    args: Tuple[Any, ...]
    kwargs: Dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    sample_id: str = ""
    target_id: str = ""
    occurrence: int = 0


class PausableForward:
    """Run a module's native ``forward`` on a worker thread, pausing at matched blocks.

    The interface deliberately keeps **two concerns separate**:

    * *pausable configuration* -- ``pause_at`` / ``name_prefix`` / ``on_pause`` --
      is passed to the constructor and is keyword-only.
    * *forward inputs* -- the tensors/kwargs fed to the model -- are passed to
      ``__call__`` inside the explicit ``forward_kwargs`` / ``forward_args``
      containers, so they can never collide with (or be shadowed by) the
      configuration above.

    Args (configuration):
        module: The module whose native ``forward`` should drive the pipeline.
        pause_at: One spec, or a sequence of specs, describing where to pause.
            A spec is (see :data:`PauseSpec`):

            * an ``nn.Module`` subclass -> matched by ``isinstance``;
            * ``"class:<glob>"`` -> glob-matched against the module class name,
              e.g. ``"class:*DecoderLayer"``;
            * any other string -> glob-matched against the qualified module
              path, e.g. ``"visual"`` or ``"language_model.layers.*"``.

            Globs use ``fnmatch`` (``*`` ``?`` ``[seq]``); ``*`` spans dots.
        name_prefix: Prepended to captured block names so the yielded
            ``ProcessRequest.name`` matches the fully-qualified name that
            downstream processors expect (e.g. ``"model"`` when ``module`` is
            ``model.model``).
        on_pause: Optional main-thread callback invoked with the
            :class:`PauseCapture` right *before* each block is yielded. Use it to
            prepare the block (e.g. materialise weights in place for a ``meta``
            placeholder) so the downstream processor sees a ready module.
    """

    def __init__(
            self,
            module: nn.Module,
            *,
            pause_at: Union[PauseSpec, Sequence[PauseSpec]],
            name_prefix: str = "",
            on_pause: Optional[Callable[[PauseCapture], None]] = None,
            run_id: str = "",
            sample_id: str = "",
            wait_timeout_s: float = 30.0,
            join_timeout_s: float = 30.0,
    ):
        if module is None:
            raise InvalidModelError("module must not be None")

        self.module = module
        self._types, self._path_globs, self._class_globs = _split_pause_specs(pause_at)
        if not self._types and not self._path_globs and not self._class_globs:
            raise InvalidModelError(
                "pause_at must contain at least one nn.Module type or name pattern"
            )
        if wait_timeout_s <= 0 or join_timeout_s <= 0:
            raise InvalidModelError("wait_timeout_s and join_timeout_s must be positive")
        self.name_prefix = name_prefix.strip(".")
        self._on_pause = on_pause
        ambient_run_id, ambient_sample_id = _PAUSE_IDENTITY.get()
        self.run_id = run_id or ambient_run_id
        self.sample_id = sample_id or ambient_sample_id
        self.wait_timeout_s = wait_timeout_s
        self.join_timeout_s = join_timeout_s

        self._resume = threading.Event()
        self._queue: "queue.Queue[Any]" = queue.Queue()
        self._handles: List[RemovableHandle] = []
        self._patched_modules: List[nn.Module] = []
        self._feedback: Any = None
        self._explicit_replace: Optional[bool] = None
        self._replace_feedback = False
        self._pending_capture: Optional[PauseCapture] = None
        self._worker: Optional[threading.Thread] = None
        self._worker_ident: Optional[int] = None
        self._worker_error: Optional[BaseException] = None
        self._running = False
        self._stopping = False
        self._occurrences: Dict[str, int] = {}
        # id() of the module currently owned by the main thread (being processed),
        # so a nested forward triggered by a processor does not re-pause.
        self._active_module_id: Optional[int] = None

    @property
    def has_live_worker(self) -> bool:
        """Return whether this session still owns a live worker thread."""
        return self._worker is not None and self._worker.is_alive()

    def __call__(
            self,
            forward_kwargs: Optional[Dict[str, Any]] = None,
            *,
            forward_args: Tuple[Any, ...] = (),
    ) -> Generator[ProcessRequest, Any, None]:
        """Run the module's forward over the given inputs, yielding at each block.

        Args:
            forward_kwargs: Keyword inputs forwarded verbatim to ``module.forward``
                (e.g. ``{"input_ids": ..., "pixel_values": ...}``).
            forward_args: Positional inputs forwarded verbatim to
                ``module.forward``. Prefer ``forward_kwargs`` for readability;
                use this only when the forward genuinely takes positionals.
        """
        if self._running:
            raise InvalidModelError("PausableForward is already running")

        args: Tuple[Any, ...] = tuple(forward_args)
        kwargs: Dict[str, Any] = dict(forward_kwargs or {})

        self._running = True
        self._worker_error = None
        self._stopping = False
        self._occurrences.clear()
        self._register_hooks()
        self._resume.set()

        self._worker = threading.Thread(
            target=self._worker_main,
            args=(args, kwargs, torch.is_grad_enabled()),
            name=f"PausableForward-{self.run_id or 'run'}-{self.sample_id or 'sample'}",
            daemon=True,
        )
        self._worker.start()

        try:
            while True:
                try:
                    item = self._queue.get(timeout=self.wait_timeout_s)
                except queue.Empty as error:
                    raise ModelslimTimeoutError(
                        f"run_id={self.run_id} sample_id={self.sample_id} "
                        "timed out waiting for native forward pause event"
                    ) from error
                if item is _SENTINEL:
                    if self._worker_error is not None:
                        raise self._worker_error
                    break

                capture: PauseCapture = item
                if self._on_pause is not None:
                    self._on_pause(capture)
                self._pending_capture = capture
                self._active_module_id = id(capture.module)
                try:
                    output = yield ProcessRequest(
                        name=capture.block_name,
                        module=capture.module,
                        args=capture.args,
                        kwargs=capture.kwargs,
                        run_id=capture.run_id,
                        sample_id=capture.sample_id,
                        target_id=capture.target_id,
                        occurrence=capture.occurrence,
                    )
                finally:
                    self._active_module_id = None
                    self._pending_capture = None

                self._feedback = output
                self._replace_feedback = (
                    self._explicit_replace
                    if self._explicit_replace is not None
                    else output is not None and output is not CONTINUE_FORWARD
                )
                self._explicit_replace = None
                self._resume.set()
        finally:
            self._teardown()

    def cancel(self) -> None:
        """Boundedly stop the worker and release this session's hooks/patch ownership."""
        self._teardown()

    def inject_inputs(self, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> None:
        """Replace the currently paused pre-hook inputs for internal replay use."""
        if self._pending_capture is None:
            raise InvalidModelError(
                f"run_id={self.run_id} sample_id={self.sample_id} is not paused at a target"
            )
        self._pending_capture.args = tuple(args)
        self._pending_capture.kwargs = dict(kwargs)

    def _set_explicit_feedback(self, *, replace: bool) -> None:
        """Mark the next feedback as an explicit Continue or ReplaceOutput."""
        if self._pending_capture is None:
            raise InvalidModelError(
                f"run_id={self.run_id} sample_id={self.sample_id} is not paused at a target"
            )
        self._explicit_replace = replace

    def _worker_main(
            self,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
            grad_enabled: bool,
    ) -> None:
        self._worker_ident = threading.get_ident()
        try:
            with torch.set_grad_enabled(grad_enabled):
                self.module(*args, **kwargs)
        except _StopForward:
            pass  # intentional early unwind; not an error
        except BaseException as exc:  # noqa: BLE001 - surfaced to the main thread
            self._worker_error = exc
            get_logger().error("Forward failed in PausableForward: %s", exc)
        finally:
            self._queue.put(_SENTINEL)
            self._worker_ident = None

    def _register_hooks(self) -> None:
        for name, module in self.module.named_modules():
            if name and self._is_pause(name, module):
                self._attach_hook(name, module)

    def _attach_hook(self, module_name: str, module: nn.Module) -> None:
        self._patch_forward(module)
        handle = module.register_forward_pre_hook(
            self._make_hook(self._public_name(module_name)),
            with_kwargs=True,
        )
        self._handles.append(handle)

    def _public_name(self, module_name: str) -> str:
        if not self.name_prefix:
            return module_name
        return f"{self.name_prefix}.{module_name}"

    def _patch_forward(self, module: nn.Module) -> None:
        with _PATCH_LOCK:
            state: Optional[_ForwardPatchState] = getattr(module, _FORWARD_PATCH_STATE, None)
            if state is None:
                original = module.forward

                def forward(*f_args: Any, **f_kwargs: Any) -> Any:
                    skip = _pop_skip(module)
                    if skip is not _NO_SKIP:
                        return skip
                    return original(*f_args, **f_kwargs)

                state = _ForwardPatchState(original=original)
                module.forward = forward
                setattr(module, _FORWARD_PATCH_STATE, state)
            state.owners.add(id(self))
            self._patched_modules.append(module)

    def _is_pause(self, name: str, module: nn.Module) -> bool:
        if self._types and isinstance(module, self._types):
            return True
        if any(fnmatchcase(name, pattern) for pattern in self._path_globs):
            return True
        class_name = module.__class__.__name__
        return any(fnmatchcase(class_name, pattern) for pattern in self._class_globs)

    def _make_hook(self, block_name: str):
        def hook(
                module: nn.Module,
                hook_args: Tuple[Any, ...],
                hook_kwargs: Dict[str, Any],
        ) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
            if threading.get_ident() != self._worker_ident:
                return hook_args, hook_kwargs
            # A processor may call module.forward on the main thread; don't
            # re-enter the pause machinery for the module we already handed out.
            if self._active_module_id is not None and id(module) == self._active_module_id:
                return hook_args, hook_kwargs

            occurrence = self._occurrences.get(block_name, 0)
            self._occurrences[block_name] = occurrence + 1
            target_id = f"{block_name}#{occurrence}"
            capture = PauseCapture(
                block_name=block_name,
                module=module,
                args=hook_args,
                kwargs=hook_kwargs,
                run_id=self.run_id,
                sample_id=self.sample_id,
                target_id=target_id,
                occurrence=occurrence,
            )
            self._queue.put(capture)
            self._resume.clear()
            if not self._resume.wait(timeout=self.wait_timeout_s):
                raise ModelslimTimeoutError(
                    f"run_id={self.run_id} sample_id={self.sample_id} "
                    f"target={target_id} timed out waiting for consumer feedback"
                )

            if self._stopping:
                raise _StopForward()

            feedback = self._feedback
            self._feedback = None
            if self._replace_feedback:
                # Align to the block *input* (the residual stream), not the
                # block's own params: the module may already be offloaded (e.g.
                # to ``meta``) by the time we resume, whereas the input tensor
                # always reflects the device/dtype the forward is running on.
                reference = _reference_tensor(capture.args, capture.kwargs)
                _set_skip(module, _align_output(reference, feedback))
            self._replace_feedback = False

            return capture.args, capture.kwargs

        return hook

    def _teardown(self) -> None:
        # Signal a paused worker to unwind instead of running the model tail.
        self._stopping = True
        self._resume.set()
        worker_timeout = False
        if self._worker is not None:
            if self._worker is not threading.current_thread():
                self._worker.join(timeout=self.join_timeout_s)
                worker_timeout = self._worker.is_alive()
            self._worker = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        for module in self._patched_modules:
            self._release_patch(module)
        self._patched_modules.clear()
        self._pending_capture = None
        self._explicit_replace = None
        self._replace_feedback = False
        self._running = False
        if worker_timeout:
            raise ModelslimTimeoutError(
                f"run_id={self.run_id} sample_id={self.sample_id} "
                f"worker did not stop within join_timeout_s={self.join_timeout_s}"
            )

    def _release_patch(self, module: nn.Module) -> None:
        with _PATCH_LOCK:
            state: Optional[_ForwardPatchState] = getattr(module, _FORWARD_PATCH_STATE, None)
            if state is None:
                return
            state.owners.discard(id(self))
            if state.owners:
                return
            module.forward = state.original
            delattr(module, _FORWARD_PATCH_STATE)


def pausable_forward(
        module: nn.Module,
        forward_kwargs: Optional[Dict[str, Any]] = None,
        *,
        pause_at: Union[PauseSpec, Sequence[PauseSpec]],
        forward_args: Tuple[Any, ...] = (),
        name_prefix: str = "",
        on_pause: Optional[Callable[[PauseCapture], None]] = None,
        run_id: str = "",
        sample_id: str = "",
        wait_timeout_s: float = 30.0,
        join_timeout_s: float = 30.0,
) -> Generator[ProcessRequest, Any, None]:
    """Functional shortcut for :class:`PausableForward`.

    Configuration (``pause_at`` / ``name_prefix`` / ``on_pause``) is keyword-only
    and kept separate from the forward inputs, which are passed explicitly via
    ``forward_kwargs`` (keyword inputs) and ``forward_args`` (positional inputs)::

        yield from pausable_forward(
            model,
            forward_kwargs={"input_ids": ..., "pixel_values": ...},
            pause_at=DecoderLayer,
            on_pause=...,
        )
    """
    return PausableForward(
        module,
        pause_at=pause_at,
        name_prefix=name_prefix,
        on_pause=on_pause,
        run_id=run_id,
        sample_id=sample_id,
        wait_timeout_s=wait_timeout_s,
        join_timeout_s=join_timeout_s,
    )(forward_kwargs, forward_args=forward_args)


def _split_pause_specs(
        pause_at: Union[PauseSpec, Sequence[PauseSpec]],
) -> Tuple[Tuple[Type[nn.Module], ...], Tuple[str, ...], Tuple[str, ...]]:
    """Split specs into (types, path globs, class-name globs).

    Strings prefixed with ``"class:"`` become class-name globs; every other
    string is a qualified-path glob. ``nn.Module`` subclasses become types.
    """
    if isinstance(pause_at, (str, type)):
        specs: Sequence[PauseSpec] = [pause_at]
    else:
        try:
            specs = list(pause_at)
        except TypeError as exc:
            raise InvalidModelError(
                f"Invalid pause_at {pause_at!r}: expected an nn.Module subclass, "
                "a name string, or a sequence of them"
            ) from exc

    types: List[Type[nn.Module]] = []
    path_globs: List[str] = []
    class_globs: List[str] = []
    for spec in specs:
        if isinstance(spec, str):
            if spec.startswith(_CLASS_PREFIX):
                pattern = spec[len(_CLASS_PREFIX):]
                if not pattern:
                    raise InvalidModelError(
                        f"Invalid pause spec {spec!r}: empty class-name pattern"
                    )
                class_globs.append(pattern)
            elif spec:
                path_globs.append(spec)
            else:
                raise InvalidModelError("Invalid pause spec '': empty path pattern")
        elif isinstance(spec, type) and issubclass(spec, nn.Module):
            types.append(spec)
        else:
            raise InvalidModelError(
                f"Invalid pause spec {spec!r}: expected an nn.Module subclass or a name string"
            )
    return tuple(types), tuple(path_globs), tuple(class_globs)


def _reference_tensor(
        args: Tuple[Any, ...],
        kwargs: Dict[str, Any],
) -> Optional[torch.Tensor]:
    """First tensor among the block inputs -- defines the residual-stream placement."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, (tuple, list)):
            for item in value:
                if isinstance(item, torch.Tensor):
                    return item
    return None


def _align_output(reference: Optional[torch.Tensor], value: Any) -> Any:
    if reference is None:
        return value

    def align(t: torch.Tensor) -> torch.Tensor:
        # Keep integer/bool tensors' dtype; only realign floating dtype.
        dtype = reference.dtype if t.is_floating_point() and reference.is_floating_point() else t.dtype
        return t.to(device=reference.device, dtype=dtype)

    if isinstance(value, torch.Tensor):
        return align(value)
    if isinstance(value, (tuple, list)):
        return type(value)(
            align(x) if isinstance(x, torch.Tensor) else x for x in value
        )
    return value


def _set_skip(module: nn.Module, value: Any) -> None:
    store: Dict[int, Any] = getattr(_SKIP_LOCAL, "outputs", None)
    if store is None:
        store = {}
        _SKIP_LOCAL.outputs = store
    store[id(module)] = value


def _pop_skip(module: nn.Module) -> Any:
    store: Dict[int, Any] = getattr(_SKIP_LOCAL, "outputs", None)
    if not store:
        return _NO_SKIP
    return store.pop(id(module), _NO_SKIP)
