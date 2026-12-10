"""The storyboard inbox: what the MCP server leaves for the app, kept on disk until the app takes it."""

from __future__ import annotations

from handlers.storyboard_inbox_handler import STORYBOARD_INBOX_FILENAME

_SENT = {"title": "Le Gardien du Phare", "doc": {"version": 1, "shots": [{"id": "02", "description": "La mer"}]}}


def test_empty_inbox_reads_as_null(client):
    response = client.get("/api/storyboard/inbox")
    assert response.status_code == 200
    assert response.json() is None


def test_put_then_get_returns_the_storyboard_as_sent(client, test_state):
    assert client.put("/api/storyboard/inbox", json=_SENT).json() == {"status": "saved"}

    assert client.get("/api/storyboard/inbox").json() == _SENT
    # On disk, in the app data folder: an app opened later still finds it.
    assert (test_state.config.app_data_dir / STORYBOARD_INBOX_FILENAME).is_file()


def test_a_new_storyboard_replaces_the_waiting_one(client):
    client.put("/api/storyboard/inbox", json=_SENT)
    newer = {"title": "Autre film", "doc": {"version": 1, "shots": []}}
    client.put("/api/storyboard/inbox", json=newer)

    assert client.get("/api/storyboard/inbox").json() == newer


def test_delete_empties_the_inbox_and_can_be_repeated(client):
    client.put("/api/storyboard/inbox", json=_SENT)

    assert client.delete("/api/storyboard/inbox").json() == {"status": "cleared"}
    assert client.get("/api/storyboard/inbox").json() is None
    assert client.delete("/api/storyboard/inbox").status_code == 200


def test_an_unreadable_inbox_file_reads_as_empty(client, test_state):
    (test_state.config.app_data_dir / STORYBOARD_INBOX_FILENAME).write_text("{not json", encoding="utf-8")

    assert client.get("/api/storyboard/inbox").json() is None
