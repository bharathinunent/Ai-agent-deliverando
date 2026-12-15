"""The spreadsheet most recently uploaded in each conversation.

The rows stay on the server: the model gets only a short description of the
file and works with it through `prepare_shipments_from_upload`, so a 100-row
file never has to pass through the model (and cannot be altered by it).
"""

from dataclasses import dataclass, field
import time

from app.services.shipment_sheet import ShipmentSheet

UPLOAD_TTL_SECONDS = 30 * 60


@dataclass
class _Upload:
    sheet: ShipmentSheet
    created_at: float = field(default_factory=time.monotonic)


class UploadStore:
    """In-memory, one file per conversation thread, with expiry."""

    def __init__(self, ttl_seconds: float = UPLOAD_TTL_SECONDS) -> None:
        self._ttl = ttl_seconds
        self._uploads: dict[str, _Upload] = {}

    def put(self, thread_id: str, sheet: ShipmentSheet) -> None:
        self._purge()
        self._uploads[thread_id] = _Upload(sheet)

    def get(self, thread_id: str) -> ShipmentSheet | None:
        self._purge()
        upload = self._uploads.get(thread_id)
        return upload.sheet if upload else None

    def forget(self, thread_id: str) -> None:
        self._uploads.pop(thread_id, None)

    def _purge(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for key in [k for k, v in self._uploads.items() if v.created_at < cutoff]:
            del self._uploads[key]
