"""Runs that stack several LoRAs: catalog LoRA recipes and saved custom LoRAs together.

Create checks every choice the way its own single-LoRA create does, stores ``loras`` with empty
refs, and wraps the prompt in each recipe's scaffold. Execute hydrates every ref against the
current models dir, so a client never sends a path and a retry re-resolves.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from _routes._errors import HTTPError
from api_types import (
    CreateMultiLoraRequest,
    ImageToVideoInputs,
    ImageToVideoRecipeParams,
    LoraChoice,
    LoraEntry,
)
from runtime_config.custom_loras import CUSTOM_LORA_NOT_DOWNLOADED, read_custom_lora
from runtime_config.model_download_specs import (
    downloaded_lora_variant_ids,
    is_lora_downloaded,
    resolve_lora_path,
)
from runtime_config.models_scanner import resolve_lora_ref
from services.features.lora_recipes import (
    LORA_RECIPES,
    LoraRecipe,
    RecipeCreateError,
    apply_recipe_prompt_template,
    get_lora_recipe,
    require_catalog_runnable,
)
from services.lora_catalog import LoraCatalogProvider

MULTI_LORA_FEATURE = "multi-lora"


def _catalog_entry(
    choice: LoraChoice,
    catalog_id: str,
    *,
    catalog: LoraCatalogProvider,
    models_dir: Path,
    device: str | None,
    hf_authenticated: bool,
) -> LoraEntry:
    recipe = _recipe_for_catalog_id(catalog_id)
    if recipe is not None and device is not None and device not in recipe.devices:
        raise RecipeCreateError(
            f"LoRA recipe '{recipe.recipe_id}' does not support device '{device}'",
            code="LORA_UNSUPPORTED_DEVICE",
        )
    item = catalog.get_lora(catalog_id)
    if item is None:
        raise RecipeCreateError(f"Catalog id '{catalog_id}' not found", code="LORA_UNKNOWN")
    require_catalog_runnable(
        item,
        models_dir=models_dir,
        hf_authenticated=hf_authenticated,
        hf_code="LORA_HF_AUTH_REQUIRED",
        model_code="LORA_UNSUPPORTED_MODEL",
    )
    installed = downloaded_lora_variant_ids(
        models_dir,
        catalog_id,
        [(variant.id, variant.filename) for variant in item.download.variants],
    )
    variant = item.download.variant_for_run(choice.variantId, installed)
    if variant is None:
        raise RecipeCreateError(
            f"Unknown variant '{choice.variantId}'", code="UNKNOWN_DOWNLOAD_VARIANT"
        )
    if not is_lora_downloaded(models_dir, catalog_id, variant.filename):
        raise RecipeCreateError(
            f"{item.name} is not downloaded. Download it first.", code="LORA_NOT_DOWNLOADED"
        )
    return LoraEntry(
        ref="",
        scale=choice.scale,
        catalogId=catalog_id,
        displayName=item.name,
        variantId=variant.id,
    )


def _custom_entry(choice: LoraChoice, custom_lora_id: str, *, models_dir: Path) -> LoraEntry:
    record = read_custom_lora(models_dir, custom_lora_id)
    if record is None:
        raise RecipeCreateError(
            f"Custom LoRA '{custom_lora_id}' was not found", code="CUSTOM_LORA_NOT_FOUND"
        )
    if not record.downloaded:
        raise RecipeCreateError(
            f"The weights of '{record.name}' are not on this computer. Add them first.",
            code=CUSTOM_LORA_NOT_DOWNLOADED,
        )
    return LoraEntry(
        ref="", scale=choice.scale, displayName=record.name, customLoraId=record.id
    )


def resolve_lora_choices(
    choices: Sequence[LoraChoice],
    *,
    catalog: LoraCatalogProvider,
    models_dir: Path,
    device: str | None,
    hf_authenticated: bool,
) -> list[LoraEntry]:
    """The stored entries of the choices, in order. Raises :class:`RecipeCreateError` on a miss."""
    entries: list[LoraEntry] = []
    for choice in choices:
        catalog_id = choice.catalogId
        if choice.recipeId is not None:
            recipe = get_lora_recipe(choice.recipeId)
            if recipe is None:
                raise RecipeCreateError(
                    f"Unknown LoRA recipe: {choice.recipeId}", code="LORA_UNKNOWN"
                )
            catalog_id = recipe.catalog_id
        if catalog_id is not None:
            entries.append(
                _catalog_entry(
                    choice,
                    catalog_id,
                    catalog=catalog,
                    models_dir=models_dir,
                    device=device,
                    hf_authenticated=hf_authenticated,
                )
            )
        else:
            assert choice.customLoraId is not None
            entries.append(_custom_entry(choice, choice.customLoraId, models_dir=models_dir))
    keys = [entry.catalogId or entry.customLoraId for entry in entries]
    if len(set(keys)) != len(keys):
        raise RecipeCreateError("A LoRA is chosen twice.", code="INVALID_GENERATION_SPEC")
    return entries


def _recipe_for_catalog_id(catalog_id: str | None) -> LoraRecipe | None:
    if catalog_id is None:
        return None
    return next(
        (recipe for recipe in LORA_RECIPES.values() if recipe.catalog_id == catalog_id), None
    )


def wrap_prompt_for_loras(prompt: str, loras: Sequence[LoraEntry]) -> str:
    """The prompt in the scaffold of every catalog recipe among ``loras``, the first outermost."""
    for entry in reversed(loras):
        recipe = _recipe_for_catalog_id(entry.catalogId)
        if recipe is not None:
            prompt = apply_recipe_prompt_template(recipe, prompt)
    return prompt


_SHEET_SCENE_LABEL = "generated video:"


def wrap_sheet_scene_for_loras(prompt: str, loras: Sequence[LoraEntry]) -> str:
    """An Ingredients prompt with only its scene half (after "Generated video:") wrapped.

    The sheet half describes the reference panels. A style scaffold belongs to the scene.
    A prompt without the label is wrapped whole.
    """
    if not loras:
        return prompt
    index = prompt.lower().find(_SHEET_SCENE_LABEL)
    if index < 0:
        return wrap_prompt_for_loras(prompt, loras)
    cut = index + len(_SHEET_SCENE_LABEL)
    scene = prompt[cut:].strip()
    return f"{prompt[:cut]} {wrap_prompt_for_loras(scene, loras)}"


def resolve_multi_lora_create(
    req: CreateMultiLoraRequest,
    *,
    catalog: LoraCatalogProvider,
    models_dir: Path,
    device: str | None,
    hf_authenticated: bool,
) -> tuple[ImageToVideoRecipeParams, ImageToVideoInputs]:
    """Validate a multi-LoRA create and build its stored params and inputs."""
    params = req.params
    loras = resolve_lora_choices(
        params.loras,
        catalog=catalog,
        models_dir=models_dir,
        device=device,
        hf_authenticated=hf_authenticated,
    )
    stored = ImageToVideoRecipeParams.model_validate(
        {
            **params.model_dump(exclude={"loras"}),
            "prompt": wrap_prompt_for_loras(params.prompt, loras),
            "loras": loras,
        }
    )
    return stored, ImageToVideoInputs(
        startFrame=req.inputs.startFrame, endFrame=req.inputs.endFrame
    )


def make_any_lora_resolver(
    *,
    catalog: LoraCatalogProvider,
    models_dir: Callable[[], Path],
) -> Callable[[list[LoraEntry]], list[LoraEntry]]:
    """Hydrate the ref of every catalog and custom entry at execution time."""

    def resolve(loras: list[LoraEntry]) -> list[LoraEntry]:
        base = models_dir()
        resolved: list[LoraEntry] = []
        for entry in loras:
            if entry.customLoraId is not None:
                record = read_custom_lora(base, entry.customLoraId)
                name = (record.name if record is not None else entry.displayName) or "This LoRA"
                if record is None or not record.downloaded:
                    raise HTTPError(
                        409,
                        f"The weights of '{name}' are not on this computer. Add them again, then retry.",
                        code=CUSTOM_LORA_NOT_DOWNLOADED,
                    )
                try:
                    resolve_lora_ref(base, record.ref)
                except ValueError as exc:
                    raise HTTPError(
                        409,
                        f"The weights of '{name}' are not on this computer. Add them again, then retry.",
                        code=CUSTOM_LORA_NOT_DOWNLOADED,
                    ) from exc
                resolved.append(entry.model_copy(update={"ref": record.ref}))
                continue
            if entry.catalogId is None or entry.ref:
                resolved.append(entry)
                continue
            item = catalog.get_lora(entry.catalogId)
            if item is None:
                raise HTTPError(
                    409, f"Catalog id '{entry.catalogId}' not found", code="LORA_UNKNOWN"
                )
            variant = (
                item.download.resolve_variant(entry.variantId)
                if entry.variantId is not None
                else item.download.legacy_variant()
            )
            if variant is None:
                raise HTTPError(
                    404, "UNKNOWN_DOWNLOAD_VARIANT", code="UNKNOWN_DOWNLOAD_VARIANT"
                )
            if not is_lora_downloaded(base, entry.catalogId, variant.filename):
                raise HTTPError(
                    409, f"LoRA '{entry.catalogId}' is not downloaded", code="LORA_NOT_DOWNLOADED"
                )
            ref = str(resolve_lora_path(base, entry.catalogId, variant.filename))
            resolved.append(entry.model_copy(update={"ref": ref}))
        return resolved

    return resolve


def lora_entries_of_spec(spec: Mapping[str, object]) -> list[LoraEntry]:
    """The stored LoRA entries of a run, or none for a row without readable ones."""
    params = spec.get("params")
    if not isinstance(params, Mapping):
        return []
    raw = cast(Mapping[str, object], params).get("loras")
    if not isinstance(raw, list):
        return []
    entries: list[LoraEntry] = []
    for item in cast(list[object], raw):
        try:
            entries.append(LoraEntry.model_validate(item))
        except ValueError:
            continue
    return entries
