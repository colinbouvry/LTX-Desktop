import type { components } from "../../../../generated/backend-openapi";
import { IC_LORA_SHEET_MAX_IMAGES, type IcLoraSheetRecipe } from "../../../../lib/ic-lora-recipes.ts";
import {
  isVideoGenerationAspectRatio,
  type OfferingId,
  withDefaultOffering,
  type VideoGenerationDuration,
  type VideoGenerationFps,
  type VideoGenerationResolution,
} from "../../../../lib/video-generation-model-specs.ts";
import { readGenerationParams } from "../../../lib/resultsFeedModel.ts";
import {
  isLocalVideoSelectionReady,
  type VideoFeatureAspectRatio,
} from "../../../lib/videoFieldPolicy.ts";
import { applyVideoSettingsChange } from "../../../lib/videoSettingsControls.ts";
import { buildMemoryMeterModel } from "../../../../lib/memory-meter.ts";
import {
  type AssetRef,
  type FeatureDefinition,
  type FeatureFormModel,
  type FeatureValues,
  type ValidationIssue,
} from "../types.ts";
import { icLoraVariantId } from "./icLoraNormalize.ts";
import {
  type IcLoraAudioMode,
  isIcLoraAudioMode,
  isSynthesizedIcLoraResolution,
  isSynthesizedIcLoraUnavailable,
  normalizeSynthesizedIcLoraValues,
  readSynthesizedCommonParams,
  type SynthesizedIcLoraCatalogSettings,
  type SynthesizedIcLoraContext,
  synthesizedIcLoraVideoOptionFields,
} from "./icLoraSynthesizedCommon.ts";
import { negativePromptField, swapDemoNegative } from "./negativePrompt.ts";
import { readAssetRef, readGenerationInputs } from "./videoFeature.ts";

type CreateIcLoraSheetRequest = components["schemas"]["CreateIcLoraSheetRequest"];
type IcLoraLipSyncModel = "fast" | "pro";

/** Why Pro lip sync cannot run with these settings, or null when it can. */
function proLipSyncBlocker(values: { model: string; resolution: string }): string | null {
  if (values.model !== "ltx-2.5-fast") return "Pro lip sync needs LTX 2.5.";
  if (values.resolution === "270p" || values.resolution === "360p") {
    return "Pro needs 540p or higher.";
  }
  return null;
}

export type IcLoraSheetSchema = {
  images: { kind: "image-assets"; value: AssetRef[] };
  /**
   * Optional speech, sent as ``inputs.audio``. The clip is cut to it with lip sync, and it
   * replaces the audio mode. Not named ``audio``: the memory meter reads that as a flag.
   */
  voice: { kind: "audio-asset"; value: AssetRef | null };
  /** The model of the voice step. The face step always runs fast, the only IC-LoRA model. */
  lipSyncModel: { kind: "options"; value: IcLoraLipSyncModel };
  prompt: { kind: "textarea" };
  negativePrompt: { kind: "textarea" };
  model: { kind: "options"; value: OfferingId };
  variant: { kind: "options"; value: string };
  aspectRatio: { kind: "options"; value: VideoFeatureAspectRatio };
  resolution: { kind: "options"; value: VideoGenerationResolution };
  duration: { kind: "options"; value: VideoGenerationDuration };
  fps: { kind: "options"; value: VideoGenerationFps };
  audioMode: { kind: "options"; value: IcLoraAudioMode };
  loraStrength: { kind: "slider"; value: number };
};

export type IcLoraSheetValues = FeatureValues<IcLoraSheetSchema>;

export type IcLoraSheetContext = SynthesizedIcLoraContext & {
  /** The packaged pre-made sheet of the example. It fills a new form and Reset. */
  seed?: AssetRef[];
};

export type IcLoraSheetCatalogSettings = SynthesizedIcLoraCatalogSettings;

function defaultsFor(
  recipe: IcLoraSheetRecipe,
  settings?: IcLoraSheetCatalogSettings | null,
): IcLoraSheetValues {
  const audio = settings?.audio_mode;
  return {
    images: [],
    voice: null,
    lipSyncModel: "fast",
    prompt: recipe.demoPrompt,
    negativePrompt: recipe.demoNegativePrompt || settings?.default_negative_prompt || "",
    model: "ltx-2.5-fast",
    variant: "",
    aspectRatio: "16:9",
    resolution: "720p",
    duration: recipe.homeDefaults.seconds,
    fps: recipe.homeDefaults.fps,
    audioMode: isIcLoraAudioMode(audio) ? audio : "generated",
    loraStrength: recipe.homeDefaults.loraStrength,
  };
}

export function readSheetImages(spec: unknown): AssetRef[] | null {
  if (typeof spec !== "object" || spec === null || !("inputs" in spec)) return null;
  const { inputs } = spec;
  if (typeof inputs !== "object" || inputs === null || !("images" in inputs)) return null;
  if (!Array.isArray(inputs.images)) return null;
  const images = inputs.images.map(readAssetRef);
  return images.every((image) => image != null) ? images : null;
}

export function createIcLoraSheetDefinition(
  recipe: IcLoraSheetRecipe,
  settings?: IcLoraSheetCatalogSettings | null,
): FeatureDefinition<
  IcLoraSheetSchema,
  CreateIcLoraSheetRequest,
  IcLoraSheetContext,
  IcLoraSheetRecipe["id"]
> {
  const defaults = defaultsFor(recipe, settings);

  function fromGeneration(spec: unknown, context: IcLoraSheetContext): IcLoraSheetValues | null {
    const params = readGenerationParams(spec);
    const images = readSheetImages(spec);
    if (!params || !images) return null;
    return {
      images,
      voice: readGenerationInputs(spec, "audio")?.audio ?? null,
      lipSyncModel: params.lipSyncModel === "pro" ? "pro" : "fast",
      aspectRatio: isVideoGenerationAspectRatio(params.aspectRatio)
        ? params.aspectRatio
        : defaults.aspectRatio,
      ...readSynthesizedCommonParams(params, context, defaults),
    };
  }

  function normalize(values: IcLoraSheetValues, context: IcLoraSheetContext): IcLoraSheetValues {
    return normalizeSynthesizedIcLoraValues<IcLoraSheetSchema>(values, context, defaults);
  }

  function validate(values: IcLoraSheetValues): ValidationIssue[] {
    const issues: ValidationIssue[] = [];
    if (values.images.length === 0) {
      issues.push({
        id: "images-required",
        fieldId: "images",
        message: "Add at least one image.",
        alwaysRevealed: true,
      });
    }
    if (values.prompt.trim() === "") {
      issues.push({
        id: "prompt-required",
        fieldId: "prompt",
        message: "Prompt is required.",
        alwaysRevealed: true,
      });
    }
    return issues;
  }

  function toCreateBody(values: IcLoraSheetValues, context?: IcLoraSheetContext): CreateIcLoraSheetRequest {
    if (values.images.length === 0) throw new Error("An image is required.");
    if (
      !isVideoGenerationAspectRatio(values.aspectRatio) ||
      !isSynthesizedIcLoraResolution(values.resolution)
    ) {
      throw new Error("A valid aspect ratio and resolution are required.");
    }
    const variantId = icLoraVariantId(values, context);
    return {
      contract_version: 1,
      inputs: {
        images: values.images.map(({ assetId }) => ({ assetId })),
        ...(values.voice ? { audio: { assetId: values.voice.assetId } } : {}),
      },
      params: {
        prompt: values.prompt.trim(),
        negativePrompt: values.negativePrompt.trim(),
        model: values.model,
        aspectRatio: values.aspectRatio,
        resolution: values.resolution,
        duration: values.duration,
        fps: values.fps,
        audioMode: values.audioMode,
        scale: values.loraStrength,
        // Read only by a voiced run. Without a voice it stays the default.
        lipSyncModel: values.voice ? values.lipSyncModel : "fast",
        // The Storyboard asks for stills. This form always makes a clip.
        output: "video",
        ...(variantId ? { variantId } : {}),
        promptProvenance: "typed",
      },
    };
  }

  function form(values: IcLoraSheetValues, context: IcLoraSheetContext): FeatureFormModel<IcLoraSheetSchema> {
    const { aspectRatio, tail } = synthesizedIcLoraVideoOptionFields<IcLoraSheetSchema>(
      values,
      context,
    );
    return {
      fields: [
        {
          kind: "image-assets",
          id: "images",
          label: "Ingredients images",
          hint: `Add a ready-made sheet, or up to ${IC_LORA_SHEET_MAX_IMAGES} images and we'll stitch them into one.`,
          dataKey: "images",
          maxCount: IC_LORA_SHEET_MAX_IMAGES,
        },
        {
          kind: "textarea",
          id: "prompt",
          label: "Prompt",
          dataKey: "prompt",
          placeholder: recipe.placeholder,
        },
        negativePromptField<IcLoraSheetSchema>(),
        {
          kind: "audio-asset",
          id: "voice",
          label: "Voice for lip sync (optional)",
          dataKey: "voice",
        },
        ...(values.voice
          ? [
              {
                kind: "options" as const,
                id: "lipSyncModel",
                label: "Lip sync model",
                tooltip:
                  "The face always comes from the fast model. Pro makes the speaking clip sharper but slower.",
                dataKey: "lipSyncModel" as const,
                options: [
                  { value: "fast" as const, label: "LTX 2.5 Fast" },
                  {
                    value: "pro" as const,
                    label: "LTX 2.5 Pro",
                    ...(proLipSyncBlocker(values)
                      ? { disabledReason: proLipSyncBlocker(values) ?? undefined }
                      : {
                          warning:
                            "Slower than Fast. Pro has no measured memory profile yet, so this runs untested and may run out of memory.",
                          warningTone: "risk" as const,
                        }),
                  },
                ],
              },
            ]
          : []),
        aspectRatio,
        ...tail,
      ],
      memory: buildMemoryMeterModel(context.specs, values, {
        fixFields: ["duration", "resolution"],
      }),
    };
  }

  function seedValues(context: IcLoraSheetContext): IcLoraSheetValues {
    return { ...withDefaultOffering(context.specs, defaults), images: context.seed ?? [], voice: null, lipSyncModel: "fast" };
  }

  return {
    id: recipe.id,
    title: recipe.title,
    defaults,
    initialValues: seedValues,
    resetValues: seedValues,
    form,
    applyChange: (values, change, context) =>
      swapDemoNegative(
        values,
        normalize(
          applyVideoSettingsChange<IcLoraSheetSchema>(
            values,
            change,
            context.specs,
            withDefaultOffering(context.specs, defaults),
          ),
          context,
        ),
        {
          demoNegative: recipe.demoNegativePrompt,
          catalogDefault: settings?.default_negative_prompt,
          changed: (before, after) =>
            (change.dataKey === "images" || change.dataKey === "prompt") &&
            (after.images !== before.images || after.prompt !== before.prompt),
        },
      ),
    normalize,
    fromGeneration,
    validate,
    toCreateBody,
    // Generate stays off until an image and a prompt exist. The run refuses a blank prompt.
    isReady: (values, context) =>
      values.images.length > 0 &&
      values.prompt.trim() !== "" &&
      isLocalVideoSelectionReady(values, context.specs),
    isUnavailable: isSynthesizedIcLoraUnavailable,
  };
}
