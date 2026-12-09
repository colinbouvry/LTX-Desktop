import { useMemo } from "react";

import { useIcLoras, useLoraCatalog } from "@/hooks/use-catalog";
import { catalogVariantKey } from "@/lib/lora-library";
import { LORA_RECIPES } from "@/lib/lora-recipes";

import { useCustomLoras } from "../../hooks/useCustomLoras";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import { STORYBOARD_EFFECTS, type StoryboardEffectId, type StoryboardShotLora } from "./storyboardModel";
import { EFFECT_RECIPE_ID } from "./storyboardRequests";

/** A LoRA the user can add to a shot. */
export type StoryboardLoraOption = {
  source: StoryboardShotLora["source"];
  id: string;
  name: string;
  group: "Styles" | "Camera and motion" | "My LoRAs";
  downloaded: boolean;
  defaultScale: number;
  // Style LoRAs also shape the image. Camera-move LoRAs only make sense on the clip.
  onImageByDefault: boolean;
  trigger: string;
};

export type StoryboardEffectOption = {
  id: StoryboardEffectId;
  name: string;
  downloaded: boolean;
  // The LTX 2.5 checkpoint of the effect: the Storyboard runs on 2.5.
  variantId: string | null;
};

export type StoryboardCatalogs = {
  loras: StoryboardLoraOption[];
  effects: StoryboardEffectOption[];
  downloadLora: (option: StoryboardLoraOption) => void;
  downloadEffect: (option: StoryboardEffectOption) => void;
  /** "loading 42%" style progress of the item being downloaded, by option id. */
  downloadProgress: (source: "catalog" | "effect", id: string, variantId?: string | null) => number | null;
  downloadError: string | null;
};

const RECIPE_MODE_BY_CATALOG_ID = new Map<string, string>(
  LORA_RECIPES.map((recipe) => [recipe.catalogId, recipe.mode]),
);

const EFFECT_NAMES: Record<StoryboardEffectId, string> = {
  "extend-end": "Extend: add seconds after",
  "extend-start": "Extend: add seconds before",
  retake: "Retake: redo a part",
  "camera-angle": "Camera angle: film it from elsewhere",
  outpaint: "Widen the frame (outpainting)",
  "clean-plate": "Clean Plate: remove people and cars",
  "water-simulation": "Water: add rain, a river, splashes",
  "upscale-4k": "Upscale to 4K",
  "refine-details": "Refine Details",
  restore: "Restore",
  deblur: "Deblur",
  decompression: "Decompression",
  colorization: "Colorization",
  "day-to-night": "Day to Night",
};

/** Every LoRA and effect a shot can use, with their download state. */
export function useStoryboardCatalogs(): StoryboardCatalogs {
  const runtime = useExploreRuntime();
  const loraCatalog = useLoraCatalog(true, runtime.api);
  const icLoraCatalog = useIcLoras(true, runtime.api);
  const customLoras = useCustomLoras();

  const loras = useMemo<StoryboardLoraOption[]>(() => {
    const catalog = loraCatalog.loras
      .filter((item) => item.lora.supported_models?.includes("LTX-2.5") ?? true)
      .map<StoryboardLoraOption>((item) => {
        const motion = RECIPE_MODE_BY_CATALOG_ID.get(item.lora.id) === "i2v";
        return {
          source: "catalog",
          id: item.lora.id,
          name: item.lora.name,
          group: motion ? "Camera and motion" : "Styles",
          downloaded: item.downloaded,
          defaultScale: item.lora.recommended_strength ?? 1,
          onImageByDefault: !motion,
          trigger: "",
        };
      });
    const custom = (customLoras.data ?? []).map<StoryboardLoraOption>((item) => ({
      source: "custom",
      id: item.id,
      name: item.name,
      group: "My LoRAs",
      downloaded: item.downloaded,
      defaultScale: 1,
      onImageByDefault: true,
      trigger: item.trigger ?? "",
    }));
    return [...catalog, ...custom];
  }, [loraCatalog.loras, customLoras.data]);

  const effects = useMemo<StoryboardEffectOption[]>(
    () =>
      STORYBOARD_EFFECTS.flatMap((id) => {
        const catalogId = EFFECT_RECIPE_ID[id];
        // Extend and Retake run on the base model: nothing to download.
        if (catalogId == null) return [{ id, name: EFFECT_NAMES[id], downloaded: true, variantId: null }];
        const item = icLoraCatalog.icLoras.find((entry) => entry.ic_lora.id === catalogId);
        if (!item) return [];
        const variant = item.ic_lora.download.variants?.find((candidate) =>
          candidate.id.startsWith("ltx-2.5__"),
        );
        const variantId = variant?.id ?? null;
        const downloaded =
          variantId != null && item.downloaded_variant_ids
            ? item.downloaded_variant_ids.includes(variantId)
            : item.downloaded;
        return [{ id, name: EFFECT_NAMES[id], downloaded, variantId }];
      }),
    [icLoraCatalog.icLoras],
  );

  return {
    loras,
    effects,
    downloadLora: (option) => {
      if (option.source === "catalog") void loraCatalog.downloadLora(option.id);
    },
    downloadEffect: (option) => {
      const catalogId = EFFECT_RECIPE_ID[option.id];
      if (catalogId != null) void icLoraCatalog.downloadIcLora(catalogId, option.variantId ?? undefined);
    },
    downloadProgress: (source, id, variantId) => {
      const key = catalogVariantKey(id, variantId ?? undefined);
      if (source === "catalog") return loraCatalog.downloadingKey === key ? loraCatalog.progress : null;
      const effectKey = catalogVariantKey(
        EFFECT_RECIPE_ID[id as StoryboardEffectId] ?? id,
        variantId ?? undefined,
      );
      return icLoraCatalog.downloadingKey === effectKey ? icLoraCatalog.progress : null;
    },
    downloadError: loraCatalog.downloadError?.message ?? icLoraCatalog.downloadError?.message ?? null,
  };
}
