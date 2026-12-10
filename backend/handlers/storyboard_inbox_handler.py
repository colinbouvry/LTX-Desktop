"""A storyboard waiting for the app, saved in storyboard_inbox.json by the MCP server.

The MCP server builds the doc from a manifest and PUTs it here; the Storyboard screen reads
it, asks before replacing the open storyboard, then clears it. The doc is the app's own
format, checked by the app when it opens it, so it is stored as given.
"""

from __future__ import annotations

import json
import logging
import os
from threading import RLock
from typing import Any, cast

from runtime_config.runtime_config import RuntimeConfig

logger = logging.getLogger(__name__)

STORYBOARD_INBOX_FILENAME = "storyboard_inbox.json"


class StoryboardInboxHandler:
    def __init__(self, lock: RLock, config: RuntimeConfig) -> None:
        self._lock = lock
        self._path = config.app_data_dir / STORYBOARD_INBOX_FILENAME

    def get(self) -> dict[str, Any] | None:
        with self._lock:
            try:
                doc: object = json.loads(self._path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                return None
            except (OSError, ValueError) as exc:
                logger.warning("Could not read %s, ignoring it: %s", self._path, exc)
                return None
            if not isinstance(doc, dict):
                return None
            return cast(dict[str, Any], doc)

    def put(self, doc: dict[str, Any]) -> None:
        with self._lock:
            tmp_path = self._path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, self._path)

    def clear(self) -> None:
        with self._lock:
            self._path.unlink(missing_ok=True)
