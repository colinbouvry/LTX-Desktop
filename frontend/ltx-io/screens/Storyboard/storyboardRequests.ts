import type { components } from "../../../generated/backend-openapi";

import { stillPrompt, videoPrompt, type StoryboardDoc, type StoryboardShot } from "./storyboardModel.ts";

type CreateIcLoraSheetRequest = components["schemas"]["CreateIcLoraSheetRequest"];
type CreateImageToVideoRequest = components["schemas"]["CreateImageToVideoRequest"];

/** The only model with the Ingredients IC-LoRA. */
export const STORYBOARD_MODEL = "ltx-2.5-fast";
/** The Ingredients Home strength (`homeDefaults.loraStrength`). */
const INGREDIENTS_STRENGTH = 1.35;
const FPS = 24;

/** The Ingredients still of a shot: a short silent run, and one image taken from it. */
export function toStillCreateBody(
  doc: StoryboardDoc,
  shot: StoryboardShot,
  variantId: string,
): CreateIcLoraSheetRequest {
  if (doc.characterImages.length === 0) throw new Error("Add the character's photos first.");
  return {
    contract_version: 1,
    inputs: { images: doc.characterImages.map(({ assetId }) => ({ assetId })) },
    params: {
      prompt: stillPrompt(doc, shot),
      negativePrompt:
        "split screen grid, reference sheet panels visible, blurry, motion blur, distorted face",
      model: STORYBOARD_MODEL,
      aspectRatio: doc.aspectRatio,
      resolution: doc.resolution,
      // The backend stores a still as its own short run whatever this says.
      duration: 3,
      fps: FPS,
      audioMode: "off",
      scale: INGREDIENTS_STRENGTH,
      lipSyncModel: "fast",
      output: "still",
      ...(variantId ? { variantId } : {}),
      promptProvenance: "typed",
    },
  };
}

/** The clip of an approved shot: its still is the first frame. */
export function toVideoCreateBody(doc: StoryboardDoc, shot: StoryboardShot): CreateImageToVideoRequest {
  const stillAssetId = shot.still?.assetId;
  if (stillAssetId == null) throw new Error("This shot has no image yet.");
  return {
    contract_version: 1,
    inputs: { startFrame: { assetId: stillAssetId }, endFrame: null },
    params: {
      prompt: videoPrompt(doc, shot),
      model: STORYBOARD_MODEL,
      aspectRatio: doc.aspectRatio,
      resolution: doc.resolution,
      duration: shot.duration,
      fps: FPS,
      cameraMotion: "none",
      negativePrompt: "",
      promptProvenance: "typed",
      passShape: "auto",
    },
  };
}
