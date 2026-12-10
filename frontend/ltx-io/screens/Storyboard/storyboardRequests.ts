import type { components } from "../../../generated/backend-openapi";

import {
  clipFrames,
  audioClipResolution,
  imageResolution,
  imageLoras,
  ingredientsClipImages,
  ingredientsClipPrompt,
  shotImages,
  stillPrompt,
  turnaroundPrompt,
  videoPrompt,
  TURNAROUND_SECONDS,
  EXTEND_SECONDS,
  RETAKE_SECONDS,
  type StoryboardEditEffectId,
  STORYBOARD_MAX_CLIP_LORAS,
  type StoryboardDoc,
  type StoryboardEffectId,
  type StoryboardEffectStep,
  type StoryboardIngredient,
  type StoryboardShot,
  type StoryboardShotLora,
} from "./storyboardModel.ts";

type CreateIcLoraSheetRequest = components["schemas"]["CreateIcLoraSheetRequest"];
type CreateIcLoraRecipeRequest = components["schemas"]["CreateIcLoraRecipeRequest"];
type CreateImageToVideoRequest = components["schemas"]["CreateImageToVideoRequest"];
type CreateMultiLoraRequest = components["schemas"]["CreateMultiLoraRequest"];
type CreateAudioToVideoRequest = components["schemas"]["CreateAudioToVideoRequest"];
type CreateExtendRequest = components["schemas"]["CreateExtendRequest"];
type CreateRetakeRequest = components["schemas"]["CreateRetakeRequest"];
type LoraChoice = components["schemas"]["LoraChoice"];

/** The only model with the Ingredients IC-LoRA. */
export const STORYBOARD_MODEL = "ltx-2.5-fast" as const;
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
      resolution: imageResolution(shot.resolution ?? doc.resolution),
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
  | { kind: "ingredients"; body: CreateIcLoraSheetRequest }
  | { kind: "multi-lora"; body: CreateMultiLoraRequest }
  | { kind: "audio-to-video"; body: CreateAudioToVideoRequest };

/**
 * A voice makes an audio-to-video clip from the still (it takes no LoRA and no end image).
 * "Clip from the ingredients" makes an Ingredients clip: the photos and the still guide it.
 * LoRAs make a multi-LoRA clip. Otherwise it is a plain image-to-video clip.
 */
export function toClipRequest(doc: StoryboardDoc, shot: StoryboardShot, variantId = ""): ClipRequest {
  const { start, end } = clipFrames(doc, shot);
  if (start == null) throw new Error("This shot has no image yet.");
  if (shot.clipFromIngredients && shot.voice == null) {
    const images = ingredientsClipImages(doc, shot);
    if (images.length < 2) throw new Error("A clip from the ingredients needs the shot's photos.");
    return {
      kind: "ingredients",
      body: {
        contract_version: 1,
        inputs: { images },
        params: {
          prompt: ingredientsClipPrompt(doc, shot),
          negativePrompt: joinNegative(STILL_NEGATIVE, shot.negativePrompt),
          // The only model with the Ingredients IC-LoRA, whatever the shot's clip model is.
          model: STORYBOARD_MODEL,
          aspectRatio: doc.aspectRatio,
          resolution: imageResolution(shot.resolution ?? doc.resolution),
          duration: shot.duration,
          fps: shot.fps,
          audioMode: "off",
          scale: shot.imageStrength,
          lipSyncModel: "fast",
          output: "video",
          extraLoras: imageLoras(shot).map(loraChoice),
          ...(shot.clipSeed != null ? { seed: shot.clipSeed } : {}),
          ...(variantId ? { variantId } : {}),
          promptProvenance: "typed",
        },
      },
    };
  }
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
        params: { ...common, resolution: audioClipResolution(common.resolution) },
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

/** What each IC-LoRA effect is told on top of the shot's scene. */
const EFFECT_PROMPT_SUFFIX: Record<Exclude<StoryboardEffectId, StoryboardEditEffectId>, string> = {
  "upscale-4k": "Sharp photographic detail, crisp faces and clothing texture, natural grain, 4K.",
  "refine-details": "Sharp photographic detail, crisp faces and clothing texture, natural grain.",
  restore: "Clean, restored footage with natural color and detail.",
  deblur: "Sharp, in-focus footage.",
  decompression: "Clean footage without compression artifacts.",
  colorization: "Natural, realistic color.",
  "day-to-night":
    "At night, cool moonlight and warm practical lights. Only the lighting changes from day to night; identical composition, framing, camera movement and motion.",
  "clean-plate": "The same scene with no people and no vehicles anywhere in the frame.",
  "water-simulation": "",
  // These two build their own prompt below.
  "camera-angle": "",
  outpaint: "",
};

/** What an effect shows when the user wrote nothing for it. */
const EFFECT_DEFAULT_TEXT: Partial<Record<StoryboardEffectId, string>> = {
  "water-simulation": "Light rain falls, with puddles forming and small splashes on the ground.",
};

/** The IC-LoRA recipe of each effect (none for the edits). 4K is Refine Details asked for 2160p. */
export const EFFECT_RECIPE_ID: Record<StoryboardEffectId, string | null> = {
  "extend-end": null,
  "extend-start": null,
  retake: null,
  "upscale-4k": "refine-details",
  "refine-details": "refine-details",
  restore: "restore",
  deblur: "deblur",
  decompression: "decompression",
  colorization: "colorization",
  "day-to-night": "day-to-night",
  "clean-plate": "clean-plate",
  "water-simulation": "water-simulation",
  "camera-angle": "crossview-prompt",
  outpaint: "outpainting",
};

/** One effect of a shot's chain, by the route it runs on. */
export type EffectRequest =
  | { kind: "ic-lora"; recipeId: string; body: CreateIcLoraRecipeRequest }
  | { kind: "extend"; body: CreateExtendRequest }
  | { kind: "retake"; body: CreateRetakeRequest };

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

/** One effect of a shot's chain, run on ``inputAssetId`` (the clip, or the effect before). */
export function toEffectRequest(
  doc: StoryboardDoc,
  shot: StoryboardShot,
  step: StoryboardEffectStep,
  inputAssetId: string,
  variantId: string | null,
): EffectRequest {
  const scene = shot.motion.trim() || shot.description.trim();
  const text = step.text.trim() || EFFECT_DEFAULT_TEXT[step.effectId] || "";
  const effectId = step.effectId;
  if (effectId === "extend-end" || effectId === "extend-start") {
    return {
      kind: "extend",
      body: {
        contract_version: 1,
        inputs: { video: { assetId: inputAssetId } },
        params: {
          prompt: [text || scene, doc.style.trim()].filter(Boolean).join(" "),
          negativePrompt: shot.negativePrompt.trim(),
          model: STORYBOARD_MODEL,
          duration: clamp(step.seconds, EXTEND_SECONDS.min, EXTEND_SECONDS.max),
          mode: effectId === "extend-end" ? "end" : "start",
          contextMode: "long",
          promptProvenance: "typed",
        },
      },
    };
  }
  if (effectId === "retake") {
    return {
      kind: "retake",
      body: {
        contract_version: 1,
        inputs: { video: { assetId: inputAssetId } },
        params: {
          prompt: [text || scene, doc.style.trim()].filter(Boolean).join(" "),
          negativePrompt: shot.negativePrompt.trim(),
          model: STORYBOARD_MODEL,
          startTime: Math.max(0, step.start),
          duration: clamp(step.seconds, RETAKE_SECONDS.min, RETAKE_SECONDS.max),
          mode: "replace_audio_and_video",
          contextMode: "long",
          promptProvenance: "typed",
        },
      },
    };
  }
  const recipeId = EFFECT_RECIPE_ID[effectId];
  if (recipeId == null) throw new Error(`No recipe for ${effectId}.`);
  const common = {
    negativePrompt: shot.negativePrompt.trim(),
    model: STORYBOARD_MODEL,
    resolution: imageResolution(shot.resolution ?? doc.resolution),
    ...(variantId ? { variantId } : {}),
  };
  if (effectId === "camera-angle") {
    const { azimuth, elevation, distance } = step.angle;
    return {
      kind: "ic-lora",
      recipeId,
      body: {
        contract_version: 1,
        inputs: { video: { assetId: inputAssetId } },
        params: {
          ...common,
          // The adapter knows only this phrase: an automatic rewrite would break it.
          prompt: `crossview. new camera angle: ${azimuth}, ${elevation}, ${distance}.`,
          promptProvenance: "enhanced",
        },
      },
    };
  }
  if (effectId === "outpaint") {
    return {
      kind: "ic-lora",
      recipeId,
      body: {
        contract_version: 1,
        inputs: { video: { assetId: inputAssetId } },
        params: {
          ...common,
          // Empty is fine: the model continues the scene into the new room.
          prompt: [step.text.trim(), step.text.trim() ? doc.style.trim() : ""].filter(Boolean).join(" "),
          outpaint: step.room,
          promptProvenance: "typed",
        },
      },
    };
  }
  // Water is told what water to add; the other effects keep the scene and add their own words.
  const prompt =
    effectId === "water-simulation"
      ? [text, doc.style.trim()]
      : [scene, doc.style.trim(), EFFECT_PROMPT_SUFFIX[effectId], text];
  return {
    kind: "ic-lora",
    recipeId,
    body: {
      contract_version: 1,
      inputs: { video: { assetId: inputAssetId } },
      params: {
        prompt: prompt.filter(Boolean).join(" "),
        negativePrompt: shot.negativePrompt.trim(),
        model: STORYBOARD_MODEL,
        resolution: effectId === "upscale-4k" ? "2160p" : imageResolution(shot.resolution ?? doc.resolution),
        ...(variantId ? { variantId } : {}),
        promptProvenance: "typed",
      },
    },
  };
}

/**
 * The turnaround clip of an ingredient: its photo turns from the front to the profile. It keeps
 * the photo's shape, so the views look like the photo.
 */
export function toTurnaroundCreateBody(
  doc: StoryboardDoc,
  ingredient: StoryboardIngredient,
  sourceAssetId: string,
): CreateImageToVideoRequest {
  return {
    contract_version: 1,
    inputs: { startFrame: { assetId: sourceAssetId }, endFrame: null },
    params: {
      prompt: turnaroundPrompt(ingredient),
      negativePrompt: "camera movement, zoom, cut, extra people, distorted face, morphing, blurry",
      model: STORYBOARD_MODEL,
      aspectRatio: "auto",
      resolution: imageResolution(doc.resolution),
      duration: TURNAROUND_SECONDS,
      fps: 24,
      cameraMotion: "static",
      promptProvenance: "typed",
      passShape: "auto",
    },
  };
}
