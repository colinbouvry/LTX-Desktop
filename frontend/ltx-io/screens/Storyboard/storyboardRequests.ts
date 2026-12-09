import type { components } from "../../../generated/backend-openapi";

import {
  clipFrames,
  imageLoras,
  shotImages,
  stillPrompt,
  videoPrompt,
  STORYBOARD_MAX_CLIP_LORAS,
  type StoryboardDoc,
  type StoryboardEffectId,
  type StoryboardShot,
  type StoryboardShotLora,
} from "./storyboardModel.ts";

type CreateIcLoraSheetRequest = components["schemas"]["CreateIcLoraSheetRequest"];
type CreateIcLoraRecipeRequest = components["schemas"]["CreateIcLoraRecipeRequest"];
type CreateImageToVideoRequest = components["schemas"]["CreateImageToVideoRequest"];
type CreateMultiLoraRequest = components["schemas"]["CreateMultiLoraRequest"];
type CreateAudioToVideoRequest = components["schemas"]["CreateAudioToVideoRequest"];
type LoraChoice = components["schemas"]["LoraChoice"];

/** The only model with the Ingredients IC-LoRA. */
export const STORYBOARD_MODEL = "ltx-2.5-fast";
const STILL_FPS = 24;
const STILL_NEGATIVE =
  "split screen grid, reference sheet panels visible, blurry, motion blur, distorted face";

function joinNegative(...parts: string[]): string {
  return parts
    .map((part) => part.trim())
    .filter((part) => part !== "")
    .join(", ");
}

function loraChoice(lora: StoryboardShotLora): LoraChoice {
  return lora.source === "catalog"
    ? { catalogId: lora.id, scale: lora.scale }
    : { customLoraId: lora.id, scale: lora.scale };
}

/** The Ingredients still of a shot: a short silent run, and one image taken from it. */
export function toStillCreateBody(
  doc: StoryboardDoc,
  shot: StoryboardShot,
  variantId: string,
): CreateIcLoraSheetRequest {
  const images = shotImages(doc, shot);
  if (images.length === 0) throw new Error("Add the character's photos first.");
  return {
    contract_version: 1,
    inputs: { images },
    params: {
      prompt: stillPrompt(doc, shot),
      negativePrompt: joinNegative(STILL_NEGATIVE, shot.negativePrompt),
      model: STORYBOARD_MODEL,
      aspectRatio: doc.aspectRatio,
      resolution: shot.resolution ?? doc.resolution,
      // The backend stores a still as its own short run whatever this says.
      duration: 3,
      fps: STILL_FPS,
      audioMode: "off",
      scale: shot.imageStrength,
      lipSyncModel: "fast",
      output: "still",
      extraLoras: imageLoras(shot).map(loraChoice),
      ...(shot.imageSeed != null ? { seed: shot.imageSeed } : {}),
      ...(variantId ? { variantId } : {}),
      promptProvenance: "typed",
    },
  };
}

/** The clip of an approved shot, by the route its settings need. */
export type ClipRequest =
  | { kind: "image-to-video"; body: CreateImageToVideoRequest }
  | { kind: "multi-lora"; body: CreateMultiLoraRequest }
  | { kind: "audio-to-video"; body: CreateAudioToVideoRequest };

/**
 * A voice makes an audio-to-video clip from the still (it takes no LoRA and no end image).
 * LoRAs make a multi-LoRA clip. Otherwise it is a plain image-to-video clip.
 */
export function toClipRequest(doc: StoryboardDoc, shot: StoryboardShot): ClipRequest {
  const { start, end } = clipFrames(doc, shot);
  if (start == null) throw new Error("This shot has no image yet.");
  if (shot.endOnNextShot && shot.voice == null && end == null) {
    throw new Error("The next shot has no image yet to end on.");
  }
  const common = {
    prompt: videoPrompt(doc, shot),
    model: shot.clipModel,
    aspectRatio: doc.aspectRatio,
    resolution: shot.resolution ?? doc.resolution,
    fps: shot.fps,
    cameraMotion: shot.cameraMotion,
    negativePrompt: shot.negativePrompt.trim(),
    promptProvenance: "typed" as const,
    passShape: "auto" as const,
    ...(shot.clipSeed != null ? { seed: shot.clipSeed } : {}),
  };
  if (shot.voice != null) {
    return {
      kind: "audio-to-video",
      body: {
        contract_version: 1,
        inputs: { audio: { assetId: shot.voice.assetId }, startFrame: { assetId: start } },
        params: common,
      },
    };
  }
  const inputs = {
    startFrame: { assetId: start },
    endFrame: end != null ? { assetId: end } : null,
  };
  if (shot.loras.length > 0) {
    return {
      kind: "multi-lora",
      body: {
        contract_version: 1,
        inputs,
        params: {
          ...common,
          duration: shot.duration,
          loras: shot.loras.slice(0, STORYBOARD_MAX_CLIP_LORAS).map(loraChoice),
        },
      },
    };
  }
  return {
    kind: "image-to-video",
    body: { contract_version: 1, inputs, params: { ...common, duration: shot.duration } },
  };
}

/** What each effect is told on top of the shot's scene. */
const EFFECT_PROMPT_SUFFIX: Record<StoryboardEffectId, string> = {
  "upscale-4k": "Sharp photographic detail, crisp faces and clothing texture, natural grain, 4K.",
  "refine-details": "Sharp photographic detail, crisp faces and clothing texture, natural grain.",
  restore: "Clean, restored footage with natural color and detail.",
  deblur: "Sharp, in-focus footage.",
  decompression: "Clean footage without compression artifacts.",
  colorization: "Natural, realistic color.",
  "day-to-night":
    "At night, cool moonlight and warm practical lights. Only the lighting changes from day to night; identical composition, framing, camera movement and motion.",
};

/** The IC-LoRA recipe of each effect. 4K is Refine Details asked for 2160p. */
export const EFFECT_RECIPE_ID: Record<StoryboardEffectId, string> = {
  "upscale-4k": "refine-details",
  "refine-details": "refine-details",
  restore: "restore",
  deblur: "deblur",
  decompression: "decompression",
  colorization: "colorization",
  "day-to-night": "day-to-night",
};

/** One effect of a shot's chain, run on ``inputAssetId`` (the clip, or the effect before). */
export function toEffectCreateBody(
  doc: StoryboardDoc,
  shot: StoryboardShot,
  effectId: StoryboardEffectId,
  inputAssetId: string,
  variantId: string | null,
): { recipeId: string; body: CreateIcLoraRecipeRequest } {
  const scene = shot.motion.trim() || shot.description.trim();
  return {
    recipeId: EFFECT_RECIPE_ID[effectId],
    body: {
      contract_version: 1,
      inputs: { video: { assetId: inputAssetId } },
      params: {
        prompt: [scene, doc.style.trim(), EFFECT_PROMPT_SUFFIX[effectId]].filter(Boolean).join(" "),
        negativePrompt: shot.negativePrompt.trim(),
        model: STORYBOARD_MODEL,
        resolution: effectId === "upscale-4k" ? "2160p" : (shot.resolution ?? doc.resolution),
        ...(variantId ? { variantId } : {}),
        promptProvenance: "typed",
      },
    },
  };
}
