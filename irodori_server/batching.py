"""Coalesce compatible segments from synchronous HTTP handlers on one inference worker."""

import logging
import threading
import time
import traceback
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, wait
from dataclasses import dataclass, field
from itertools import islice

from irodori_tts.inference_runtime import SamplingRequest, SamplingResult, batch_compatibility_key


@dataclass(eq=False)
class _Item:
    request: SamplingRequest
    key: tuple | None
    cancel_event: threading.Event | None
    arrived: float = field(default_factory=time.monotonic)
    result: Future = field(default_factory=Future)


class SynthesisBatcher:
    def __init__(
        self,
        size: int,
        wait_ms: float,
        synthesize: Callable[[list[SamplingRequest]], list[SamplingResult]],
    ):
        self.size = size
        self.wait_seconds = wait_ms / 1000
        self.synthesize = synthesize
        self.pending: list[_Item] = []
        self.condition = threading.Condition()
        self.worker: threading.Thread | None = None
        self.closed = False

    def run(
        self, requests: list[SamplingRequest], *, cancel_event: threading.Event | None = None
    ) -> list[SamplingResult]:
        items = [_Item(r, batch_compatibility_key(r), cancel_event) for r in requests]
        with self.condition:
            if self.closed:
                raise RuntimeError("The inference worker has shut down.")
            if self.worker is None:
                worker = threading.Thread(target=self._work, name="irodori-inference", daemon=True)
                worker.start()
                self.worker = worker
            self.pending.extend(items)
            self.condition.notify()
        # A sibling may still be reading this caller's temporary reference on failure.
        wait([item.result for item in items])
        return [item.result.result() for item in items]

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        if self.worker is not None:
            self.worker.join()

    def _work(self):
        while batch := self._next_batch():
            self._synthesize(batch)
            del batch

    def _next_batch(self) -> list[_Item]:
        with self.condition:
            while True:
                self.condition.wait_for(lambda: self.closed or self.pending)
                if not self.pending:
                    return []
                oldest = self.pending[0]
                batch = [oldest]
                if oldest.key is not None:
                    compatible = (item for item in self.pending[1:] if item.key == oldest.key)
                    batch.extend(islice(compatible, self.size - 1))
                    remaining = oldest.arrived + self.wait_seconds - time.monotonic()
                    if len(batch) < self.size and remaining > 0 and not self.closed:
                        self.condition.wait(min(remaining, threading.TIMEOUT_MAX))
                        continue
                for item in batch:
                    self.pending.remove(item)
                return batch

    def _synthesize(self, batch: list[_Item]):
        # A disconnected SSE caller may have waited behind an in-flight batch.
        active = []
        for item in batch:
            if item.cancel_event is not None and item.cancel_event.is_set():
                item.result.set_exception(CancelledError())
            else:
                active.append(item)
        if not active:
            return
        batch = active
        try:
            results = self.synthesize([item.request for item in batch])
            if len(results) != len(batch):
                raise RuntimeError("The runtime returned an unexpected number of audio results.")
            for item, result in zip(batch, results, strict=True):
                item.result.set_result(result)
            return
        except Exception as exc:
            if len(batch) == 1:
                traceback.clear_frames(exc.__traceback__)
                batch[0].result.set_exception(exc)
                return
            logging.getLogger("uvicorn.error").warning(
                "Batch of %d failed, retrying each segment individually: %s", len(batch), str(exc)
            )
        # Leave the exception handler before retrying so its traceback releases device tensors.
        for item in batch:
            self._synthesize([item])
