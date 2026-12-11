import { z } from "zod";

/**
 * A storyboard: one character, given once by photos, and a list of shots. Each shot gets a
 * still first (an Ingredients still, so the character stays the same), the user approves it,
 * then the still starts an image-to-video clip. The clips go in shot order onto a timeline.
 *
 * Pure: the store and the screen call these, and the tests run them under node.
 */

export const STORYBOARD_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:2", "4:5", "21:9"] as const;
// 1440p and 2160p are for clips: their first pass runs at half the size (1920x1088 for 2160p),
// so they hold real detail where 1080p holds a 544p pass. 1088p is that 4K first pass on its own:
// the same detail without the slow second pass, to upscale afterwards. Images and IC-LoRA effects
// stay at 1080p.
export const STORYBOARD_RESOLUTIONS = ["540p", "720p", "1080p", "1088p", "1440p", "2160p"] as const;
export const STORYBOARD_SHOT_DURATIONS = [3, 4, 5, 6, 8, 10] as const;

export type StoryboardAspectRatio = (typeof STORYBOARD_ASPECT_RATIOS)[number];
export type StoryboardResolution = (typeof STORYBOARD_RESOLUTIONS)[number];
export const STORYBOARD_RESOLUTION_LABELS: Record<StoryboardResolution, string> = {
  "540p": "540p",
  "720p": "720p",
  "1080p": "1080p",
  "1088p": "1088p (4K first pass; Fast only, to upscale)",
  "1440p": "1440p (clip; image 1080p)",
  "2160p": "4K (clip; image 1080p, about 3x slower)",
};
export type StoryboardImageResolution = "540p" | "720p" | "1080p";

/** The resolution an image or IC-LoRA run of a clip at ``resolution`` uses: at most 1080p. */
export function imageResolution(resolution: StoryboardResolution): StoryboardImageResolution {
  return resolution === "1088p" || resolution === "1440p" || resolution === "2160p" ? "1080p" : resolution;
}
/** Audio to video has no first-pass-only 1088p: it runs the same 1920x1088 frame at 1080p. */
export function audioClipResolution(
  resolution: StoryboardResolution,
): Exclude<StoryboardResolution, "1088p"> {
  return resolution === "1088p" ? "1080p" : resolution;
}
export type StoryboardShotDuration = (typeof STORYBOARD_SHOT_DURATIONS)[number];

export const STORYBOARD_CLIP_MODELS = ["ltx-2.5-fast", "ltx-2.3-fast", "ltx-2.5-pro"] as const;
/** How each clip model is named in the shot options. */
export const STORYBOARD_CLIP_MODEL_LABELS: Record<(typeof STORYBOARD_CLIP_MODELS)[number], string> = {
  "ltx-2.5-fast": "LTX 2.5 Fast",
  "ltx-2.3-fast": "LTX 2.3 Fast",
  "ltx-2.5-pro": "LTX 2.5 Pro (sharper, much slower)",
};
export const STORYBOARD_FPS = [24, 25, 48, 50] as const;
export const STORYBOARD_CAMERA_MOTIONS = [
  "none",
  "static",
  "dolly_in",
  "dolly_out",
  "dolly_left",
  "dolly_right",
  "jib_up",
  "jib_down",
  "focus_shift",
] as const;
/**
 * What can run on a finished clip, one after the other: video IC-LoRA effects, and the edits
 * that make it longer (extend) or redo a part of it (retake).
 */
export const STORYBOARD_EFFECTS = [
  "extend-end",
  "extend-start",
  "retake",
  "camera-angle",
  "outpaint",
  "clean-plate",
  "water-simulation",
  "day-to-night",
  "colorization",
  "restore",
  "deblur",
  "decompression",
  "refine-details",
  "upscale-4k",
] as const;
/** The edits among them: no LoRA to download, and they take a length (and a start). */
export const STORYBOARD_EDIT_EFFECTS = ["extend-end", "extend-start", "retake"] as const;
export const EXTEND_SECONDS = { min: 2, max: 20, default: 4 } as const;
export const RETAKE_SECONDS = { min: 2, max: 10, default: 2 } as const;
/** The camera moves the CrossView adapter knows, in its own words. */
export const CAMERA_AZIMUTHS = [
  "same angle",
  "slightly to the left",
  "slightly to the right",
  "to the left",
  "to the right",
  "far to the left",
  "far to the right",
] as const;
export const CAMERA_ELEVATIONS = ["lower", "same height", "higher"] as const;
export const CAMERA_DISTANCES = ["closer", "same distance", "further"] as const;
/** Room outpainting can add on one side, as a share of the frame's width or height. */
export const OUTPAINT_SHARES = [0, 0.1, 0.15, 0.25, 0.5, 1] as const;
/** Ingredients takes at most this many photos, common and per-shot together. */
export const STORYBOARD_MAX_IMAGES = 10;
/** The Ingredients still stacks at most this many LoRAs on top of its own. */
export const STORYBOARD_MAX_IMAGE_LORAS = 3;
/** A clip stacks at most this many LoRAs. */
export const STORYBOARD_MAX_CLIP_LORAS = 4;
export const STORYBOARD_DEFAULT_IMAGE_STRENGTH = 1.35;

export type StoryboardClipModel = (typeof STORYBOARD_CLIP_MODELS)[number];
export type StoryboardFps = (typeof STORYBOARD_FPS)[number];
export type StoryboardCameraMotion = (typeof STORYBOARD_CAMERA_MOTIONS)[number];
export type StoryboardEffectId = (typeof STORYBOARD_EFFECTS)[number];
export type StoryboardEditEffectId = (typeof STORYBOARD_EDIT_EFFECTS)[number];

const DEFAULT_SHOT_DURATION: StoryboardShotDuration = 5;

const assetRefSchema = z.object({ assetId: z.string() });

/** A queued generation, and its output once it succeeds. */
const jobSchema = z.object({
  generationId: z.string(),
  assetId: z.string().nullable(),
});

/** The still of a shot: an Ingredients run, or the user's own image (no generation). */
const stillSchema = z.object({
  generationId: z.string().nullable(),
  assetId: z.string().nullable(),
});

/** A LoRA of a shot: from the catalog or one of the user's saved LoRAs. */
const shotLoraSchema = z.object({
  source: z.enum(["catalog", "custom"]),
  id: z.string(),
  name: z.string(),
  scale: z.number(),
  // Also shapes the shot's image (a style). Camera-move LoRAs only touch the clip.
  onImage: z.boolean(),
  // Words the LoRA was trained on. They are added to the prompt.
  trigger: z.string().default(""),
});

/**
 * One effect of the chain: its own words and timing, the run, and the clip it was given. A new
 * input makes the run out of date.
 */
const effectStepSchema = z.object({
  effectId: z.enum(STORYBOARD_EFFECTS),
  // What the effect should do or show (the water, what happens next, the new take).
  text: z.string().default(""),
  // Extend: seconds added. Retake: seconds redone, from ``start``.
  seconds: z.number().default(EXTEND_SECONDS.default),
  start: z.number().default(0),
  // Camera angle: where the new camera stands.
  angle: z
    .object({
      azimuth: z.enum(CAMERA_AZIMUTHS),
      elevation: z.enum(CAMERA_ELEVATIONS),
      distance: z.enum(CAMERA_DISTANCES),
    })
    .default({ azimuth: "to the right", elevation: "same height", distance: "same distance" }),
  // Outpaint: the room added on each side. The default turns 16:9 into about 21:9.
  room: z
    .object({ left: z.number(), right: z.number(), top: z.number(), bottom: z.number() })
    .default({ left: 0.15, right: 0.15, top: 0, bottom: 0 }),
  job: jobSchema.extend({ fromAssetId: z.string() }).nullable(),
});

const shotSchema = z.object({
  id: z.string(),
  description: z.string(),
  duration: z.literal(STORYBOARD_SHOT_DURATIONS),
  still: stillSchema.nullable(),
  approved: z.boolean(),
  // The still the clip started from (and ended on): a new still makes the clip out of date.
  video: jobSchema
    .extend({ fromStillAssetId: z.string(), toStillAssetId: z.string().nullable().default(null) })
    .nullable(),
  // The storyboard ingredients in this shot (null: all of them), and photos of this shot only.
  ingredientIds: z.array(z.string()).nullable().default(null),
  images: z.array(assetRefSchema).default([]),
  // Words for the image only (framing, pose), and for the clip only (what moves).
  imageDetails: z.string().default(""),
  motion: z.string().default(""),
  negativePrompt: z.string().default(""),
  imageStrength: z.number().default(STORYBOARD_DEFAULT_IMAGE_STRENGTH),
  imageSeed: z.number().int().nullable().default(null),
  // Off for a shot where the face is hidden (seen from behind, in shadow).
  showFace: z.boolean().default(true),
  loras: z.array(shotLoraSchema).default([]),
  clipModel: z.enum(STORYBOARD_CLIP_MODELS).default("ltx-2.5-fast"),
  fps: z.literal(STORYBOARD_FPS).default(24),
  cameraMotion: z.enum(STORYBOARD_CAMERA_MOTIONS).default("none"),
  // null keeps the storyboard's resolution.
  resolution: z.enum(STORYBOARD_RESOLUTIONS).nullable().default(null),
  clipSeed: z.number().int().nullable().default(null),
  // The clip ends on the next shot's image, for a seamless cut.
  endOnNextShot: z.boolean().default(false),
  // The clip is an Ingredients run: the photos (and the still) guide every frame, so a face or a
  // place the camera reveals keeps its likeness. The model frames the shot itself from the words.
  clipFromIngredients: z.boolean().default(false),
  // A voice track: the clip is made from it, with the lips following.
  voice: assetRefSchema.nullable().default(null),
  effects: z.array(effectStepSchema).default([]),
  // The HDR version of the final clip, and the clip it was made from (a new one makes it stale).
  hdr: z.object({ fromAssetId: z.string(), assetId: z.string() }).nullable().default(null),
  // The finished version (RIFE, Real-ESRGAN, HDR10) of the final clip, and the clip it came from.
  finished: z.object({ fromAssetId: z.string(), assetId: z.string() }).nullable().default(null),
});

/** A shot saved before ingredients were per shot: "use the storyboard's photos" off means none. */
function migrateShot(raw: unknown): unknown {
  if (raw == null || typeof raw !== "object") return raw;
  const { useCommonImages, ...shot } = raw as Record<string, unknown>;
  return useCommonImages === false && shot.ingredientIds === undefined
    ? { ...shot, ingredientIds: [] }
    : shot;
}

const migratedShotSchema = z.preprocess(migrateShot, shotSchema);

/**
 * A short clip that turns the ingredient around from one of its photos. Once it is done, frames
 * taken along it (three-quarter, profile…) are added to the ingredient's photos.
 */
const turnaroundSchema = jobSchema.extend({
  sourceAssetId: z.string(),
  views: z.number().int(),
  // The frames were added to the photos (or the attempt failed): nothing more to do.
  done: z.boolean(),
});

/** A character, a prop, a place…: its photos and the words that describe it. */
const ingredientSchema = z.object({
  id: z.string(),
  name: z.string(),
  description: z.string(),
  images: z.array(assetRefSchema),
  turnaround: turnaroundSchema.nullable().default(null),
});

/** The id the photos of a storyboard saved before named ingredients get. */
export const LEGACY_INGREDIENT_ID = "character";

/** A storyboard saved with one set of character photos: they become one ingredient. */
function migrateDoc(raw: unknown): unknown {
  if (raw == null || typeof raw !== "object") return raw;
  const { characterImages, characterDescription, ...doc } = raw as Record<string, unknown>;
  if (doc.ingredients !== undefined) return doc;
  const images = Array.isArray(characterImages) ? characterImages : [];
  const description = typeof characterDescription === "string" ? characterDescription : "";
  return {
    ...doc,
    ingredients:
      images.length > 0 || description.trim() !== ""
        ? [{ id: LEGACY_INGREDIENT_ID, name: "Character", description, images }]
        : [],
  };
}

export const STORYBOARD_FINISH_MODELS = ["realesrgan-x4plus", "realesr-animevideov3"] as const;

/** How "Finish clips" works on each final clip, on this computer. */
const finishSettingsSchema = z.object({
  // Twice the frame rate (RIFE).
  interpolate: z.boolean().default(true),
  // 2 doubles the size (Real-ESRGAN), 1 keeps it.
  upscale: z.union([z.literal(1), z.literal(2)]).default(2),
  // An HEVC 10-bit file tagged HDR10.
  hdr10: z.boolean().default(true),
  // The photo model keeps skin and fabric; the anime one is much faster and smoother.
  model: z.enum(STORYBOARD_FINISH_MODELS).default("realesrgan-x4plus"),
  // Film grain on the brightness, new every frame: 0 for none, 6 for a subtle 35 mm grain.
  grain: z.number().int().min(0).max(20).default(0),
});

export type StoryboardFinishSettings = z.infer<typeof finishSettingsSchema>;
export const DEFAULT_FINISH_SETTINGS: StoryboardFinishSettings = {
  interpolate: true,
  upscale: 2,
  hdr10: true,
  model: "realesrgan-x4plus",
  grain: 0,
};

const docObjectSchema = z.object({
  version: z.literal(1),
  ingredients: z.array(ingredientSchema),
  style: z.string(),
  aspectRatio: z.enum(STORYBOARD_ASPECT_RATIOS),
  resolution: z.enum(STORYBOARD_RESOLUTIONS),
  shots: z.array(migratedShotSchema),
  // The project the last "Send to timeline" went to.
  projectId: z.string().nullable(),
  finish: finishSettingsSchema.default(DEFAULT_FINISH_SETTINGS),
});

const docSchema = z.preprocess(migrateDoc, docObjectSchema);

export type StoryboardJob = z.infer<typeof jobSchema>;
export type StoryboardShot = z.infer<typeof shotSchema>;
export type StoryboardShotLora = z.infer<typeof shotLoraSchema>;
export type StoryboardIngredient = z.infer<typeof ingredientSchema>;
export type StoryboardTurnaround = z.infer<typeof turnaroundSchema>;
export type StoryboardEffectStep = z.infer<typeof effectStepSchema>;
/** The per-shot settings the form edits. */
export type StoryboardShotPatch = Partial<
  Pick<
    StoryboardShot,
    | "description"
    | "duration"
    | "images"
    | "ingredientIds"
    | "imageDetails"
    | "motion"
    | "negativePrompt"
    | "imageStrength"
    | "imageSeed"
    | "showFace"
    | "loras"
    | "clipModel"
    | "fps"
    | "cameraMotion"
    | "resolution"
    | "clipSeed"
    | "endOnNextShot"
    | "clipFromIngredients"
    | "voice"
  >
>;
export type StoryboardDoc = z.infer<typeof docObjectSchema>;

export function emptyStoryboard(): StoryboardDoc {
  return {
    version: 1,
    ingredients: [],
    style: "",
    aspectRatio: "16:9",
    resolution: "720p",
    shots: [],
    projectId: null,
    finish: DEFAULT_FINISH_SETTINGS,
  };
}

/** A saved storyboard, or an empty one when the saved data is missing or unreadable. */
export function parseStoryboardDoc(json: string | null): StoryboardDoc {
  if (json == null) return emptyStoryboard();
  try {
    const parsed = docSchema.safeParse(JSON.parse(json));
    return parsed.success ? parsed.data : emptyStoryboard();
  } catch {
    return emptyStoryboard();
  }
}

/** A storyboard the MCP server left in the backend's inbox, with the name to ask about. */
/**
 * A storyboard the MCP server sent. "replace" opens it in place of the current one (after
 * asking); "update" only brings its runs into the open storyboard (mergeStoryboardRuns).
 */
export type StoryboardInbox = { title: string; doc: StoryboardDoc; mode: "replace" | "update" };

/** The inbox's storyboard, or null when it is missing, not a storyboard, or has no shot. */
export function readStoryboardInbox(raw: unknown): StoryboardInbox | null {
  if (raw == null || typeof raw !== "object") return null;
  const { title, doc, mode } = raw as { title?: unknown; doc?: unknown; mode?: unknown };
  const parsed = docSchema.safeParse(doc);
  if (!parsed.success || parsed.data.shots.length === 0) return null;
  const name = typeof title === "string" && title.trim() ? title.trim() : "Untitled storyboard";
  return { title: name, doc: parsed.data, mode: mode === "update" ? "update" : "replace" };
}

/**
 * Brings the runs of a storyboard the MCP server sent into the open one, shot by shot (same
 * id): its image, approval, clip, effect runs, finished clip and resolution. The words and settings of the
 * open storyboard stay; its shots the update does not name, and the update's other shots,
 * are left alone. What the update made wins: it was sent on purpose, after the open one.
 */
export function mergeStoryboardRuns(
  doc: StoryboardDoc,
  update: StoryboardDoc,
): { doc: StoryboardDoc; changed: number } {
  const incoming = new Map(update.shots.map((shot) => [shot.id, shot]));
  let changed = 0;
  const shots = doc.shots.map((shot) => {
    const sent = incoming.get(shot.id);
    if (!sent) return shot;
    const next = { ...shot };
    if (sent.still != null) {
      next.still = sent.still;
      next.approved = sent.approved;
    } else if (sent.approved) {
      next.approved = true;
    }
    if (sent.video != null) next.video = sent.video;
    if (sent.effects.some((step) => step.job != null)) next.effects = sent.effects;
    if (sent.finished != null) next.finished = sent.finished;
    if (sent.resolution != null) next.resolution = sent.resolution;
    if (JSON.stringify(next) === JSON.stringify(shot)) return shot;
    changed += 1;
    return next;
  });
  return { doc: changed > 0 ? { ...doc, shots } : doc, changed };
}

function mapShot(
  doc: StoryboardDoc,
  shotId: string,
  update: (shot: StoryboardShot) => StoryboardShot,
): StoryboardDoc {
  return { ...doc, shots: doc.shots.map((shot) => (shot.id === shotId ? update(shot) : shot)) };
}

export function addShot(doc: StoryboardDoc, shotId: string): StoryboardDoc {
  const shot = shotSchema.parse({
    id: shotId,
    description: "",
    duration: DEFAULT_SHOT_DURATION,
    still: null,
    approved: false,
    video: null,
  });
  return { ...doc, shots: [...doc.shots, shot] };
}

/** A copy of a shot right after it, with its settings and none of its images or clips. */
export function duplicateShot(doc: StoryboardDoc, shotId: string, newShotId: string): StoryboardDoc {
  const index = doc.shots.findIndex((shot) => shot.id === shotId);
  if (index < 0) return doc;
  const source = doc.shots[index];
  const copy: StoryboardShot = {
    ...source,
    id: newShotId,
    still: null,
    approved: false,
    video: null,
    effects: source.effects.map((step) => ({ ...step, job: null })),
    hdr: null,
    finished: null,
  };
  return { ...doc, shots: [...doc.shots.slice(0, index + 1), copy, ...doc.shots.slice(index + 1)] };
}

export function removeShot(doc: StoryboardDoc, shotId: string): StoryboardDoc {
  return { ...doc, shots: doc.shots.filter((shot) => shot.id !== shotId) };
}

/** Moves a shot one place up (-1) or down (+1). Past either end it stays put. */
export function moveShot(doc: StoryboardDoc, shotId: string, offset: -1 | 1): StoryboardDoc {
  const from = doc.shots.findIndex((shot) => shot.id === shotId);
  const to = from + offset;
  if (from < 0 || to < 0 || to >= doc.shots.length) return doc;
  const shots = [...doc.shots];
  [shots[from], shots[to]] = [shots[to], shots[from]];
  return { ...doc, shots };
}

export function editShot(
  doc: StoryboardDoc,
  shotId: string,
  patch: StoryboardShotPatch,
): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({ ...shot, ...patch }));
}

/** A new still is queued: the old approval was for another picture. */
export function startStill(doc: StoryboardDoc, shotId: string, generationId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({
    ...shot,
    still: { generationId, assetId: null },
    approved: false,
  }));
}

/** The user's own image is the shot's still. It needs approving like a made one. */
export function setOwnStill(doc: StoryboardDoc, shotId: string, assetId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({
    ...shot,
    still: { generationId: null, assetId },
    approved: false,
  }));
}

/** The images a shot's clip starts and ends on: its still, and the next shot's when it ends there. */
export function clipFrames(
  doc: StoryboardDoc,
  shot: StoryboardShot,
): { start: string | null; end: string | null } {
  const index = doc.shots.findIndex((candidate) => candidate.id === shot.id);
  const next = index >= 0 ? doc.shots[index + 1] : undefined;
  return {
    start: shot.still?.assetId ?? null,
    end:
      shot.endOnNextShot && shot.voice == null && !shot.clipFromIngredients
        ? (next?.still?.assetId ?? null)
        : null,
  };
}

/** A clip is queued from the shot's current still (and the next shot's, when it ends there). */
export function startVideo(doc: StoryboardDoc, shotId: string, generationId: string): StoryboardDoc {
  const target = doc.shots.find((shot) => shot.id === shotId);
  if (!target) return doc;
  const { start, end } = clipFrames(doc, target);
  return mapShot(doc, shotId, (shot) =>
    start == null
      ? shot
      : {
          ...shot,
          video: { generationId, assetId: null, fromStillAssetId: start, toStillAssetId: end },
        },
  );
}

/** Records the output of a finished still or clip. A generation the board no longer holds is ignored. */
export function finishJob(doc: StoryboardDoc, generationId: string, assetId: string): StoryboardDoc {
  let changed = false;
  const ingredients = doc.ingredients.map((ingredient) => {
    const turnaround = ingredient.turnaround;
    if (turnaround?.generationId !== generationId || turnaround.assetId === assetId) return ingredient;
    changed = true;
    return { ...ingredient, turnaround: { ...turnaround, assetId } };
  });
  const shots = doc.shots.map((shot) => {
    if (shot.still?.generationId === generationId && shot.still.assetId !== assetId) {
      changed = true;
      return { ...shot, still: { ...shot.still, assetId } };
    }
    if (shot.video?.generationId === generationId && shot.video.assetId !== assetId) {
      changed = true;
      return { ...shot, video: { ...shot.video, assetId } };
    }
    const stepIndex = shot.effects.findIndex(
      (step) => step.job?.generationId === generationId && step.job.assetId !== assetId,
    );
    if (stepIndex >= 0) {
      changed = true;
      return {
        ...shot,
        effects: shot.effects.map((step, index) =>
          index === stepIndex && step.job ? { ...step, job: { ...step.job, assetId } } : step,
        ),
      };
    }
    return shot;
  });
  return changed ? { ...doc, ingredients, shots } : doc;
}

/** Approve or un-approve a shot. Only a shot with a finished still can be approved. */
export function toggleApproved(doc: StoryboardDoc, shotId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) =>
    shot.still?.assetId == null ? shot : { ...shot, approved: !shot.approved },
  );
}

/**
 * The clip was made from an older still of this shot. Without the board, only the start
 * image is checked; with it, the end image (the next shot's) is checked too.
 */
export function isVideoStale(shot: StoryboardShot, doc?: StoryboardDoc): boolean {
  if (shot.video == null) return false;
  if (shot.video.fromStillAssetId !== shot.still?.assetId) return true;
  if (doc == null) return false;
  return (shot.video.toStillAssetId ?? null) !== clipFrames(doc, shot).end;
}

/** The finished, current clip of a shot, before effects. */
function currentClip(doc: StoryboardDoc, shot: StoryboardShot): { generationId: string; assetId: string } | null {
  return shot.video?.assetId != null && !isVideoStale(shot, doc)
    ? { generationId: shot.video.generationId, assetId: shot.video.assetId }
    : null;
}

/** What effect ``index`` of a shot takes: the clip, or the output of the effect before it. */
function effectInput(doc: StoryboardDoc, shot: StoryboardShot, index: number): string | null {
  if (index === 0) return currentClip(doc, shot)?.assetId ?? null;
  const previous = shot.effects[index - 1];
  return isEffectDone(doc, shot, index - 1) ? (previous.job?.assetId ?? null) : null;
}

/** The effect ran on the input it has now, and finished. */
export function isEffectDone(doc: StoryboardDoc, shot: StoryboardShot, index: number): boolean {
  const job = shot.effects[index]?.job;
  return job != null && job.assetId != null && job.fromAssetId === effectInput(doc, shot, index);
}

/** The effect was queued on the input it has now and has not finished (or it failed). */
export function isEffectStarted(doc: StoryboardDoc, shot: StoryboardShot, index: number): boolean {
  const job = shot.effects[index]?.job;
  return job != null && job.assetId == null && job.fromAssetId === effectInput(doc, shot, index);
}

/** The effects that can start now: per shot, the first one not run on its current input. */
export function effectsReadyToRun(
  doc: StoryboardDoc,
): { shotId: string; index: number; effectId: StoryboardEffectId; inputAssetId: string }[] {
  return doc.shots.flatMap((shot) => {
    for (let index = 0; index < shot.effects.length; index += 1) {
      if (isEffectDone(doc, shot, index)) continue;
      if (isEffectStarted(doc, shot, index)) return [];
      const inputAssetId = effectInput(doc, shot, index);
      return inputAssetId == null
        ? []
        : [{ shotId: shot.id, index, effectId: shot.effects[index].effectId, inputAssetId }];
    }
    return [];
  });
}

export function startEffect(
  doc: StoryboardDoc,
  shotId: string,
  index: number,
  generationId: string,
  fromAssetId: string,
): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({
    ...shot,
    effects: shot.effects.map((step, stepIndex) =>
      stepIndex === index ? { ...step, job: { generationId, assetId: null, fromAssetId } } : step,
    ),
  }));
}

export function isEditEffect(effectId: StoryboardEffectId): boolean {
  return (STORYBOARD_EDIT_EFFECTS as readonly string[]).includes(effectId);
}

function newEffectStep(effectId: StoryboardEffectId): StoryboardEffectStep {
  return {
    effectId,
    text: "",
    seconds: effectId === "retake" ? RETAKE_SECONDS.default : EXTEND_SECONDS.default,
    start: 0,
    angle: { azimuth: "to the right", elevation: "same height", distance: "same distance" },
    room: { left: 0.15, right: 0.15, top: 0, bottom: 0 },
    job: null,
  };
}

/**
 * A new effect list. The steps before the first change keep their runs; a step moved or kept
 * keeps its words and timing.
 */
export function setEffects(doc: StoryboardDoc, shotId: string, effectIds: StoryboardEffectId[]): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => {
    let same = true;
    const unused = [...shot.effects];
    const effects = effectIds.map((effectId, index) => {
      same = same && shot.effects[index]?.effectId === effectId;
      if (same) {
        unused.splice(unused.indexOf(shot.effects[index]), 1);
        return shot.effects[index];
      }
      const kept = unused.findIndex((step) => step.effectId === effectId);
      const step = kept >= 0 ? unused.splice(kept, 1)[0] : newEffectStep(effectId);
      return { ...step, job: null };
    });
    return { ...shot, effects };
  });
}

/** New words or timing for one step: it and the steps after it run again. */
export function editEffectStep(
  doc: StoryboardDoc,
  shotId: string,
  index: number,
  patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>,
): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({
    ...shot,
    effects: shot.effects.map((step, stepIndex) =>
      stepIndex === index ? { ...step, ...patch, job: null } : stepIndex > index ? { ...step, job: null } : step,
    ),
  }));
}

/** Forget the run of effect ``index`` and after, so they run again (after a failure). */
export function clearEffectsFrom(doc: StoryboardDoc, shotId: string, index: number): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({
    ...shot,
    effects: shot.effects.map((step, stepIndex) => (stepIndex >= index ? { ...step, job: null } : step)),
  }));
}

/** The final clip of a shot: after every effect, or none while the chain is unfinished. */
export function finalClip(
  doc: StoryboardDoc,
  shot: StoryboardShot,
): { generationId: string; assetId: string } | null {
  const clip = currentClip(doc, shot);
  if (clip == null || shot.effects.length === 0) return clip;
  const last = shot.effects.length - 1;
  const job = shot.effects[last].job;
  return isEffectDone(doc, shot, last) && job?.assetId != null
    ? { generationId: job.generationId, assetId: job.assetId }
    : null;
}

/** Shots with a description and no still yet: what "Generate all images" queues. */
export function shotsNeedingStill(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter((shot) => shot.still == null && shot.description.trim() !== "");
}

/** Approved shots whose clip is missing or older than the still: what "Generate all videos" queues. */
export function shotsReadyForVideo(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter(
    (shot) =>
      shot.approved && shot.still?.assetId != null && (shot.video == null || isVideoStale(shot, doc)),
  );
}

/** The HDR version of the shot's current final clip, when it was made from that clip. */
export function hdrClip(doc: StoryboardDoc, shot: StoryboardShot): string | null {
  const clip = finalClip(doc, shot);
  return clip != null && shot.hdr != null && shot.hdr.fromAssetId === clip.assetId ? shot.hdr.assetId : null;
}

/** Shots with a final clip and no current HDR version: what "Make HDR versions" converts. */
export function shotsNeedingHdr(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter((shot) => finalClip(doc, shot) != null && hdrClip(doc, shot) == null);
}

export function setHdr(doc: StoryboardDoc, shotId: string, fromAssetId: string, assetId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({ ...shot, hdr: { fromAssetId, assetId } }));
}

/** The finished version of the shot's current final clip, when it was made from that clip. */
export function finishedClip(doc: StoryboardDoc, shot: StoryboardShot): string | null {
  const clip = finalClip(doc, shot);
  return clip != null && shot.finished != null && shot.finished.fromAssetId === clip.assetId
    ? shot.finished.assetId
    : null;
}

/** Shots with a final clip and no current finished version: what "Finish clips" processes. */
export function shotsNeedingFinish(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter((shot) => finalClip(doc, shot) != null && finishedClip(doc, shot) == null);
}

export function setFinished(
  doc: StoryboardDoc,
  shotId: string,
  fromAssetId: string,
  assetId: string,
): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => ({ ...shot, finished: { fromAssetId, assetId } }));
}

/**
 * The clips to put on the timeline, in shot order: each shot's current final clip, or the
 * version made from it, the finished one first, then the HDR one. ``ownAsset`` marks those
 * versions: an asset of their own, not the output of a queued run.
 */
export function timelineClips(
  doc: StoryboardDoc,
): { shotId: string; generationId: string; assetId: string; ownAsset: boolean }[] {
  return doc.shots.flatMap((shot) => {
    const clip = finalClip(doc, shot);
    if (!clip) return [];
    const version = finishedClip(doc, shot) ?? hdrClip(doc, shot);
    return [
      { shotId: shot.id, generationId: clip.generationId, assetId: version ?? clip.assetId, ownAsset: version != null },
    ];
  });
}

/** Every generation the board follows: ingredient views being made, stills, clips, and effects. */
export function trackedGenerationIds(doc: StoryboardDoc): string[] {
  const turnarounds = doc.ingredients.flatMap((ingredient) =>
    ingredient.turnaround && !ingredient.turnaround.done ? [ingredient.turnaround.generationId] : [],
  );
  return [...turnarounds, ...doc.shots.flatMap((shot) => [
    ...(shot.still?.generationId != null ? [shot.still.generationId] : []),
    ...(shot.video ? [shot.video.generationId] : []),
    ...shot.effects.flatMap((step) => (step.job ? [step.job.generationId] : [])),
  ])];
}

export function addIngredient(doc: StoryboardDoc, ingredientId: string): StoryboardDoc {
  const ingredient: StoryboardIngredient = {
    id: ingredientId,
    name: "",
    description: "",
    images: [],
    turnaround: null,
  };
  return { ...doc, ingredients: [...doc.ingredients, ingredient] };
}

export function editIngredient(
  doc: StoryboardDoc,
  ingredientId: string,
  patch: Partial<Omit<StoryboardIngredient, "id">>,
): StoryboardDoc {
  return {
    ...doc,
    ingredients: doc.ingredients.map((ingredient) =>
      ingredient.id === ingredientId ? { ...ingredient, ...patch } : ingredient,
    ),
  };
}

/** Removes an ingredient from the storyboard and from every shot that picked it. */
export function removeIngredient(doc: StoryboardDoc, ingredientId: string): StoryboardDoc {
  return {
    ...doc,
    ingredients: doc.ingredients.filter((ingredient) => ingredient.id !== ingredientId),
    shots: doc.shots.map((shot) =>
      shot.ingredientIds?.includes(ingredientId)
        ? { ...shot, ingredientIds: shot.ingredientIds.filter((id) => id !== ingredientId) }
        : shot,
    ),
  };
}

/** Turns one ingredient on or off in a shot. The first change turns "all" into an explicit list. */
export function toggleShotIngredient(doc: StoryboardDoc, shotId: string, ingredientId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) => {
    const current = shot.ingredientIds ?? doc.ingredients.map((ingredient) => ingredient.id);
    const ingredientIds = current.includes(ingredientId)
      ? current.filter((id) => id !== ingredientId)
      : doc.ingredients.map((ingredient) => ingredient.id).filter((id) => id === ingredientId || current.includes(id));
    return { ...shot, ingredientIds };
  });
}

/** The ingredients in a shot, in storyboard order. */
export function shotIngredients(doc: StoryboardDoc, shot: StoryboardShot): StoryboardIngredient[] {
  const ids = shot.ingredientIds;
  return ids == null ? doc.ingredients : doc.ingredients.filter((ingredient) => ids.includes(ingredient.id));
}

/** The Ingredients photos of a shot's image: its ingredients', then its own, at most ten. */
export function shotImages(doc: StoryboardDoc, shot: StoryboardShot): { assetId: string }[] {
  const all = [...shotIngredients(doc, shot).flatMap((ingredient) => ingredient.images), ...shot.images];
  const seen = new Set<string>();
  return all
    .filter(({ assetId }) => (seen.has(assetId) ? false : (seen.add(assetId), true)))
    .slice(0, STORYBOARD_MAX_IMAGES);
}

const DEFAULT_CHARACTER = "The main character, as shown in the reference images.";

function joinWords(...parts: string[]): string {
  return parts
    .map((part) => part.trim())
    .filter((part) => part !== "")
    .join(" ");
}

/** The trigger words of the LoRAs, the ones the prompt does not already hold. */
function loraTriggers(loras: StoryboardShotLora[], prompt: string): string {
  const lower = prompt.toLowerCase();
  return joinWords(
    ...loras.map((lora) => lora.trigger).filter((trigger) => !lower.includes(trigger.trim().toLowerCase())),
  );
}

/** The LoRAs that shape the shot's image, in order, within the Ingredients limit. */
export function imageLoras(shot: StoryboardShot): StoryboardShotLora[] {
  return shot.loras.filter((lora) => lora.onImage).slice(0, STORYBOARD_MAX_IMAGE_LORAS);
}

/** What the reference sheet shows: each ingredient of the shot, by name and description. */
function sheetDescription(doc: StoryboardDoc, shot: StoryboardShot): string {
  const parts = shotIngredients(doc, shot)
    .filter((ingredient) => ingredient.images.length > 0)
    .map((ingredient) => {
      const name = ingredient.name.trim();
      const description = ingredient.description.trim();
      if (name && description) return `${name}: ${description.replace(/[.\s]+$/, "")}.`;
      return name || description ? `${(name || description).replace(/[.\s]+$/, "")}.` : "";
    })
    .filter((part) => part !== "");
  return parts.length > 0 ? parts.join(" ") : DEFAULT_CHARACTER;
}

/** The Ingredients prompt of a shot's still, in the recipe's two-part format. */
export function stillPrompt(doc: StoryboardDoc, shot: StoryboardShot): string {
  const character = sheetDescription(doc, shot);
  const base = joinWords(shot.description, shot.imageDetails, doc.style);
  const scene = joinWords(base, loraTriggers(imageLoras(shot), base));
  const face = shot.showFace ? " The character's face is clearly visible." : "";
  return `Reference sheet: ${character} Generated video: ${scene}${face}`;
}

/**
 * The Ingredients clip prompt: the sheet, then the whole shot (what is seen and what moves). The
 * still is one of the panels, so the model has the framing too, though it is not the first frame.
 */
export function ingredientsClipPrompt(doc: StoryboardDoc, shot: StoryboardShot): string {
  const character = sheetDescription(doc, shot);
  const base = joinWords(shot.description, shot.imageDetails, shot.motion, doc.style);
  const scene = joinWords(base, loraTriggers(imageLoras(shot), base));
  const face = shot.showFace ? " The character's face is clearly visible." : "";
  return `Reference sheet: ${character} Generated video: ${scene}${face}`;
}

/** The panels of an Ingredients clip: the shot's photos, then its still (within the limit). */
export function ingredientsClipImages(doc: StoryboardDoc, shot: StoryboardShot): { assetId: string }[] {
  const still = shot.still?.assetId;
  const photos = shotImages(doc, shot).filter(({ assetId }) => assetId !== still);
  if (still == null) return photos;
  return [...photos.slice(0, STORYBOARD_MAX_IMAGES - 1), { assetId: still }];
}

/** The image-to-video prompt of a shot: one continuous take of what happens from the still on. */
export function videoPrompt(doc: StoryboardDoc, shot: StoryboardShot): string {
  const base = joinWords(shot.motion.trim() || shot.description, doc.style);
  return joinWords(base, loraTriggers(shot.loras, base));
}

/** How long the turnaround clip runs. */
export const TURNAROUND_SECONDS = 5;
export const TURNAROUND_DEFAULT_VIEWS = 3;
export const TURNAROUND_MAX_VIEWS = 6;

/** How many new views an ingredient can still take: its photos stop at the Ingredients limit. */
export function turnaroundRoom(ingredient: StoryboardIngredient): number {
  return Math.max(0, Math.min(TURNAROUND_MAX_VIEWS, STORYBOARD_MAX_IMAGES - ingredient.images.length));
}

/**
 * Where the views are taken along the clip: evenly after its start (the start is the photo it
 * came from), the last one on its final frame (null).
 */
export function turnaroundTimes(views: number, durationSec: number = TURNAROUND_SECONDS): (number | null)[] {
  const count = Math.max(1, Math.floor(views));
  return Array.from({ length: count }, (_, index) =>
    index === count - 1 ? null : Math.round(((index + 1) * durationSec * 100) / count) / 100,
  );
}

/** The image-to-video prompt that turns the ingredient from facing the camera to its profile. */
export function turnaroundPrompt(ingredient: StoryboardIngredient): string {
  const name = ingredient.name.trim();
  const description = ingredient.description.trim().replace(/[.\s]+$/, "");
  const subject = (name && description ? `${name}, ${description}` : name || description) || "The subject";
  return (
    // Asked for plainly ("slowly turn"), the model reaches the profile in under two seconds and
    // the later views are all profiles. Pacing the turn over the whole shot spreads the angles.
    `${subject}. They turn their head and shoulders very slowly and steadily, and the turn lasts ` +
    "the whole shot: at the start they face the camera, halfway through they are at a " +
    "three-quarter view, and only at the very end do they reach a full side profile. The camera " +
    "does not move. Same face, same clothes, neutral expression. The background and the lighting " +
    "stay the same."
  );
}

/** A turnaround clip was queued for an ingredient; it replaces any earlier one. */
export function startTurnaround(
  doc: StoryboardDoc,
  ingredientId: string,
  generationId: string,
  sourceAssetId: string,
  views: number,
): StoryboardDoc {
  return editIngredient(doc, ingredientId, {
    turnaround: { generationId, assetId: null, sourceAssetId, views, done: false },
  });
}

/** Ingredients whose turnaround clip is finished and whose views are not taken yet. */
export function turnaroundsToExtract(
  doc: StoryboardDoc,
): { ingredientId: string; generationId: string; assetId: string; views: number }[] {
  return doc.ingredients.flatMap((ingredient) => {
    const turnaround = ingredient.turnaround;
    if (!turnaround || turnaround.done || turnaround.assetId == null) return [];
    return [
      {
        ingredientId: ingredient.id,
        generationId: turnaround.generationId,
        assetId: turnaround.assetId,
        views: turnaround.views,
      },
    ];
  });
}

/**
 * Adds the views taken from a turnaround to the ingredient's photos (new ones only, within the
 * limit) and closes the turnaround. A turnaround that was replaced meanwhile is left alone.
 */
export function addTurnaroundViews(
  doc: StoryboardDoc,
  ingredientId: string,
  generationId: string,
  assetIds: string[],
): StoryboardDoc {
  const ingredient = doc.ingredients.find((candidate) => candidate.id === ingredientId);
  const turnaround = ingredient?.turnaround;
  if (!ingredient || turnaround?.generationId !== generationId) return doc;
  const known = new Set(ingredient.images.map((image) => image.assetId));
  const added = assetIds.filter((assetId) => (known.has(assetId) ? false : (known.add(assetId), true)));
  return editIngredient(doc, ingredientId, {
    images: [...ingredient.images, ...added.map((assetId) => ({ assetId }))].slice(0, STORYBOARD_MAX_IMAGES),
    turnaround: { ...turnaround, done: true },
  });
}

/** Gives up on a turnaround (its clip failed or its frames could not be taken). */
export function closeTurnaround(doc: StoryboardDoc, ingredientId: string, generationId: string): StoryboardDoc {
  const turnaround = doc.ingredients.find((candidate) => candidate.id === ingredientId)?.turnaround;
  if (turnaround?.generationId !== generationId) return doc;
  return editIngredient(doc, ingredientId, { turnaround: { ...turnaround, done: true } });
}
