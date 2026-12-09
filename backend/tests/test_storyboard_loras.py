"""Storyboard LoRAs: styles stacked on the Ingredients still, and several LoRAs on one clip."""

from __future__ import annotations

from pathlib import Path

import pytest

from api_types import LoraEntry
from runtime_config.model_download_specs import resolve_lora_path
from services.features.ic_lora_recipes import IC_LORA_RECIPES
from services.features.lora_recipes import apply_recipe_prompt_template, get_lora_recipe
from services.features.multi_lora import make_any_lora_resolver
from services.features.video.ic_lora_sheet_recipe import IcLoraSheetRecipeExecutor
from inference.interrupt import GenerationCancelledError
from api_types import IcLoraGenerateCancelledResponse
from tests.fakes.generation import FakeJobSession
from tests.test_ingredients_recipe import (
    _create,
    _install_ingredients,
    _png,
    _register_image,
    _sheet_job,
)

_SCENE = "the panda pours a cup."
_TWO_PART = f"Reference sheet: a panda with a red scarf. Generated video: {_SCENE}"


@pytest.fixture
def cuda_recipe_device(monkeypatch) -> None:
    # The device gate reads the real accelerator ("cpu" on CI). Cozy Felt runs on cuda and mps.
    from handlers import queued_generation_handler

    monkeypatch.setattr(queued_generation_handler, "accelerator_backend", lambda: "cuda")


def _install_cozy_felt(test_state) -> Path:
    path = resolve_lora_path(
        test_state.config.default_models_dir, "cozy-felt-style", "CozyFelt.safetensors"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x00" * 64)
    return path


def test_a_style_on_an_ingredients_still_is_stored_after_it_and_wraps_only_the_scene(
    client, test_state, fake_services, create_fake_model_files, cuda_recipe_device, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install_ingredients(fake_services, test_state)
    _install_cozy_felt(test_state)
    image = _register_image(client, _png(tmp_path / "a.png"))
    response = _create(
        client,
        {"images": [{"assetId": image}]},
        prompt=_TWO_PART,
        output="still",
        extraLoras=[{"catalogId": "cozy-felt-style", "scale": 0.8}],
    )
    assert response.status_code == 200, response.text
    params = response.json()["spec"]["params"]
    assert [(lora["catalogId"], lora["scale"]) for lora in params["loras"]] == [
        ("ingredients", params["loras"][0]["scale"]),
        ("cozy-felt-style", 0.8),
    ]
    recipe = get_lora_recipe("cozy-felt")
    assert recipe is not None
    # The sheet half still describes the panels; only the scene carries the style scaffold.
    assert params["prompt"] == (
        "Reference sheet: a panda with a red scarf. Generated video: "
        + apply_recipe_prompt_template(recipe, _SCENE)
    )
    assert "extraLoras" not in params


def test_create_refuses_the_same_lora_twice_and_a_lora_that_is_not_downloaded(
    client, test_state, fake_services, create_fake_model_files, cuda_recipe_device, tmp_path: Path
) -> None:
    create_fake_model_files()
    _install_ingredients(fake_services, test_state)
    image = _register_image(client, _png(tmp_path / "a.png"))
    missing = _create(
        client,
        {"images": [{"assetId": image}]},
        output="still",
        extraLoras=[{"catalogId": "cozy-felt-style", "scale": 1.0}],
    )
    assert missing.status_code == 422, missing.text
    assert missing.json()["code"] == "LORA_NOT_DOWNLOADED"

    _install_cozy_felt(test_state)
    twice = _create(
        client,
        {"images": [{"assetId": image}]},
        output="still",
        extraLoras=[
            {"catalogId": "cozy-felt-style", "scale": 1.0},
            {"recipeId": "cozy-felt", "scale": 0.5},
        ],
    )
    assert twice.status_code == 422, twice.text


class _KwargsRecorder:
    def __init__(self) -> None:
        self.kwargs: dict[str, object] = {}

    def generate_local_reserved(self, request: object, **kwargs: object) -> object:
        del request
        self.kwargs = kwargs
        return IcLoraGenerateCancelledResponse(status="cancelled")


def test_a_sheet_run_hands_the_stacked_lora_paths_to_the_ic_lora_run(
    test_state, fake_services, create_fake_model_files, tmp_path: Path
) -> None:
    create_fake_model_files()
    weights = _install_cozy_felt(test_state)
    generation, assets, outputs = _sheet_job(tmp_path, duration=3, fps=24)
    params = generation.spec["params"]
    assert isinstance(params, dict)
    params["loras"] = [
        *params["loras"],
        LoraEntry(ref="", scale=0.8, catalogId="cozy-felt-style", variantId="default").model_dump(
            mode="json"
        ),
    ]
    models_dir = test_state.config.default_models_dir
    recorder = _KwargsRecorder()
    executor = IcLoraSheetRecipeExecutor(
        recorder,
        assets,
        lambda: models_dir,
        recipe=IC_LORA_RECIPES["ingredients"],
        lora_resolver=make_any_lora_resolver(
            catalog=fake_services.lora_catalog_provider, models_dir=lambda: models_dir
        ),
    )
    with pytest.raises(GenerationCancelledError):
        executor.execute(generation, outputs, FakeJobSession())
    assert recorder.kwargs["extra_loras"] == ((str(weights.resolve()), 0.8),)


def test_the_ic_lora_pipeline_is_rebuilt_when_the_stacked_loras_change(
    test_state, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files()
    pipeline = fake_services.ic_lora_pipeline
    test_state.pipelines.load_ic_lora("ingredients.safetensors", mode="streaming_models_loading")
    created = pipeline.create_count
    # The same load again is served from the cache, so the count below means a real rebuild.
    test_state.pipelines.load_ic_lora("ingredients.safetensors", mode="streaming_models_loading")
    assert pipeline.create_count == created
    test_state.pipelines.load_ic_lora(
        "ingredients.safetensors",
        mode="streaming_models_loading",
        extra_loras=(("style.safetensors", 0.8),),
    )
    # A cached pipeline without the style would render the shot unstyled.
    assert pipeline.create_count == created + 1
    assert pipeline.last_extra_loras == (("style.safetensors", 0.8),)
