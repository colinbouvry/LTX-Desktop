import { z } from "zod";

/**
 * A storyboard: one character, given once by photos, and a list of shots. Each shot gets a
 * still first (an Ingredients still, so the character stays the same), the user approves it,
 * then the still starts an image-to-video clip. The clips go in shot order onto a timeline.
 *
 * Pure: the store and the screen call these, and the tests run them under node.
 */

export const STORYBOARD_ASPECT_RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:2", "4:5", "21:9"] as const;
export const STORYBOARD_RESOLUTIONS = ["540p", "720p", "1080p"] as const;
export const STORYBOARD_SHOT_DURATIONS = [3, 4, 5, 6, 8, 10] as const;

export type StoryboardAspectRatio = (typeof STORYBOARD_ASPECT_RATIOS)[number];
export type StoryboardResolution = (typeof STORYBOARD_RESOLUTIONS)[number];
export type StoryboardShotDuration = (typeof STORYBOARD_SHOT_DURATIONS)[number];

const DEFAULT_SHOT_DURATION: StoryboardShotDuration = 5;

/** A queued generation, and its output once it succeeds. */
const jobSchema = z.object({
  generationId: z.string(),
  assetId: z.string().nullable(),
});

const shotSchema = z.object({
  id: z.string(),
  description: z.string(),
  duration: z.literal(STORYBOARD_SHOT_DURATIONS),
  still: jobSchema.nullable(),
  approved: z.boolean(),
  // The still the clip started from: a new still makes the clip out of date.
  video: jobSchema.extend({ fromStillAssetId: z.string() }).nullable(),
});

const docSchema = z.object({
  version: z.literal(1),
  characterImages: z.array(z.object({ assetId: z.string() })),
  characterDescription: z.string(),
  style: z.string(),
  aspectRatio: z.enum(STORYBOARD_ASPECT_RATIOS),
  resolution: z.enum(STORYBOARD_RESOLUTIONS),
  shots: z.array(shotSchema),
  // The project the last "Send to timeline" went to.
  projectId: z.string().nullable(),
});

export type StoryboardJob = z.infer<typeof jobSchema>;
export type StoryboardShot = z.infer<typeof shotSchema>;
export type StoryboardDoc = z.infer<typeof docSchema>;

export function emptyStoryboard(): StoryboardDoc {
  return {
    version: 1,
    characterImages: [],
    characterDescription: "",
    style: "",
    aspectRatio: "16:9",
    resolution: "720p",
    shots: [],
    projectId: null,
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

function mapShot(
  doc: StoryboardDoc,
  shotId: string,
  update: (shot: StoryboardShot) => StoryboardShot,
): StoryboardDoc {
  return { ...doc, shots: doc.shots.map((shot) => (shot.id === shotId ? update(shot) : shot)) };
}

export function addShot(doc: StoryboardDoc, shotId: string): StoryboardDoc {
  const shot: StoryboardShot = {
    id: shotId,
    description: "",
    duration: DEFAULT_SHOT_DURATION,
    still: null,
    approved: false,
    video: null,
  };
  return { ...doc, shots: [...doc.shots, shot] };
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
  patch: Partial<Pick<StoryboardShot, "description" | "duration">>,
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

/** A clip is queued from the shot's current still. */
export function startVideo(doc: StoryboardDoc, shotId: string, generationId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) =>
    shot.still?.assetId == null
      ? shot
      : { ...shot, video: { generationId, assetId: null, fromStillAssetId: shot.still.assetId } },
  );
}

/** Records the output of a finished still or clip. A generation the board no longer holds is ignored. */
export function finishJob(doc: StoryboardDoc, generationId: string, assetId: string): StoryboardDoc {
  let changed = false;
  const shots = doc.shots.map((shot) => {
    if (shot.still?.generationId === generationId && shot.still.assetId !== assetId) {
      changed = true;
      return { ...shot, still: { ...shot.still, assetId } };
    }
    if (shot.video?.generationId === generationId && shot.video.assetId !== assetId) {
      changed = true;
      return { ...shot, video: { ...shot.video, assetId } };
    }
    return shot;
  });
  return changed ? { ...doc, shots } : doc;
}

/** Approve or un-approve a shot. Only a shot with a finished still can be approved. */
export function toggleApproved(doc: StoryboardDoc, shotId: string): StoryboardDoc {
  return mapShot(doc, shotId, (shot) =>
    shot.still?.assetId == null ? shot : { ...shot, approved: !shot.approved },
  );
}

/** The clip was made from an older still of this shot. */
export function isVideoStale(shot: StoryboardShot): boolean {
  return shot.video != null && shot.video.fromStillAssetId !== shot.still?.assetId;
}

/** Shots with a description and no still yet: what "Generate all images" queues. */
export function shotsNeedingStill(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter((shot) => shot.still == null && shot.description.trim() !== "");
}

/** Approved shots whose clip is missing or older than the still: what "Generate all videos" queues. */
export function shotsReadyForVideo(doc: StoryboardDoc): StoryboardShot[] {
  return doc.shots.filter(
    (shot) => shot.approved && shot.still?.assetId != null && (shot.video == null || isVideoStale(shot)),
  );
}

/** The clips to put on the timeline, in shot order: each shot's finished, current clip. */
export function timelineClips(doc: StoryboardDoc): { shotId: string; assetId: string }[] {
  return doc.shots.flatMap((shot) =>
    shot.video?.assetId != null && !isVideoStale(shot)
      ? [{ shotId: shot.id, assetId: shot.video.assetId }]
      : [],
  );
}

/** Every generation the board follows, stills and clips. */
export function trackedGenerationIds(doc: StoryboardDoc): string[] {
  return doc.shots.flatMap((shot) => [
    ...(shot.still ? [shot.still.generationId] : []),
    ...(shot.video ? [shot.video.generationId] : []),
  ]);
}

const DEFAULT_CHARACTER = "The main character, as shown in the reference images.";

function withStyle(text: string, style: string): string {
  const trimmedStyle = style.trim();
  return trimmedStyle ? `${text.trim()} ${trimmedStyle}` : text.trim();
}

/** The Ingredients prompt of a shot's still, in the recipe's two-part format. */
export function stillPrompt(doc: StoryboardDoc, shot: StoryboardShot): string {
  const character = doc.characterDescription.trim() || DEFAULT_CHARACTER;
  const scene = withStyle(shot.description, doc.style);
  return `Reference sheet: ${character} Generated video: ${scene} The character's face is clearly visible.`;
}

/** The image-to-video prompt of a shot: one continuous take of what happens from the still on. */
export function videoPrompt(doc: StoryboardDoc, shot: StoryboardShot): string {
  return withStyle(shot.description, doc.style);
}
