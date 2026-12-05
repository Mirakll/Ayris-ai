"""Настоящий subprocess для проверки срока жизни render PCM после timeout."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from ayris.audio.render_reference import decode_batch
from ayris.core.models import JsonObject
from ayris.workers.base import Worker, method
from ayris.workers.protocol import AudioChunk, open_audio


class AecReferenceWorker(Worker):
    """Читает PCM лишь после сигнала теста, даже если RPC уже отменён."""

    kind = "test"

    @method()
    def render_reference(self, params: JsonObject) -> JsonObject:
        chunk = AudioChunk.from_params(params)
        data = b""
        if chunk is not None:
            self.context.emit("render_entered", {"block": chunk.block})
            gate = Path(str(self.params["gate"]))
            deadline = time.monotonic() + 20
            # Моделирует native read, который нельзя прервать отменой Future.
            while not gate.exists():
                if time.monotonic() > deadline:
                    raise TimeoutError("Тест не освободил reader")
                time.sleep(0.01)
            with open_audio(chunk) as view:
                data = bytes(view)
        packets, overflow = decode_batch(params, data)
        result: JsonObject = {"count": len(packets), "overflow": overflow}
        if chunk is not None:
            result.update(block=chunk.block, sha256=hashlib.sha256(data).hexdigest())
            self.context.emit("render_checked", result)
        return result
