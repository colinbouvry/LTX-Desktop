"""The Pocket TTS pipeline's process-level side effects, without loading a model.

Found while integrating: `pocket_tts` calls `torch.set_num_threads(1)` when its model
module is imported -- a process-wide setting, in a process where torch also does
CPU-side work for LTX.
"""

from __future__ import annotations

from pathlib import Path

import torch

from services.tts_pipeline.pocket_tts_pipeline import (
    _import_pocket_tts,
    _write_local_config,
    list_pack_voices,
)


def _fake_pack(root: Path) -> Path:
    lang = root / "languages" / "french_24l"
    (lang / "embeddings").mkdir(parents=True)
    (lang / "model.safetensors").write_bytes(b"0")
    (lang / "tokenizer.model").write_bytes(b"0")
    for name in ("paul", "estelle", "eve"):
        (lang / "embeddings" / f"{name}.safetensors").write_bytes(b"0")
    return root


def test_import_leaves_the_torch_thread_count_alone():
    before = torch.get_num_threads()
    wanted = 3 if before != 3 else 2
    torch.set_num_threads(wanted)
    try:
        _import_pocket_tts()
        assert torch.get_num_threads() == wanted
    finally:
        torch.set_num_threads(before)


def test_local_config_points_every_remote_path_at_the_pack(tmp_path: Path):
    pack = _fake_pack(tmp_path / "pocket-tts-fr")
    _, configs_dir = _import_pocket_tts()

    config = _write_local_config(pack, "french_24l", configs_dir)

    text = config.read_text(encoding="utf-8")
    assert "hf://" not in text
    lang = (pack / "languages" / "french_24l").resolve().as_posix()
    assert f'weights_path: "{lang}/model.safetensors"' in text
    assert f'weights_path_without_voice_cloning: "{lang}/model.safetensors"' in text
    assert f'tokenizer_path: "{lang}/tokenizer.model"' in text
    # Everything else is the packaged config, untouched.
    assert "num_layers: 24" in text


def test_voices_are_the_embedding_files(tmp_path: Path):
    pack = _fake_pack(tmp_path / "pocket-tts-fr")

    voices = list_pack_voices(str(pack), "french_24l")

    assert [v.id for v in voices] == ["estelle", "eve", "paul"]
    assert {v.language for v in voices} == {"fr-fr"}
