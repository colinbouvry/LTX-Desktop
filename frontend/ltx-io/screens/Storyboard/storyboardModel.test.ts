import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";

import {
  LEGACY_INGREDIENT_ID,
  addIngredient,
  addShot,
  addTurnaroundViews,
  audioClipResolution,
  clipFrames,
  editEffectStep,
  editIngredient,
  editShot,
  effectsReadyToRun,
  emptyStoryboard,
  finishJob,
  imageResolution,
  isVideoStale,
  mergeStoryboardRuns,
  moveShot,
  parseStoryboardDoc,
  readStoryboardInbox,
  setEffects,
  setFinished,
  setHdr,
  shotsNeedingFinish,
  shotImages,
  shotsNeedingStill,
  shotsReadyForVideo,
  startEffect,
  startStill,
  startTurnaround,
  startVideo,
  stillPrompt,
  trackedGenerationIds,
  turnaroundTimes,
  turnaroundsToExtract,
  timelineClips,
  toggleApproved,
  toggleShotIngredient,
  type StoryboardDoc,
  type StoryboardShotLora,
} from "./storyboardModel.ts";
import { toClipRequest, toEffectRequest, toStillCreateBody } from "./storyboardRequests.ts";

/** The manifest example the MCP tests turn into this doc (ltx_storyboard_load). */
const manifestExample = JSON.parse(
  readFileSync(
    fileURLToPath(new URL("../../../../shared/fixtures/storyboard-manifest-example.json", import.meta.url)),
    "utf8",
  ),
) as { doc: unknown };

/** A board of shots that each have an approved, finished still and a finished clip from it. */
function boardWithClips(ids: string[]): StoryboardDoc {
  let doc = emptyStoryboard();
  for (const id of ids) {
    doc = addShot(doc, id);
    doc = editShot(doc, id, { description: `shot ${id}` });
    doc = startStill(doc, id, `still-gen-${id}`);
    doc = finishJob(doc, `still-gen-${id}`, `still-${id}`);
    doc = toggleApproved(doc, id);
    doc = startVideo(doc, id, `video-gen-${id}`);
    doc = finishJob(doc, `video-gen-${id}`, `video-${id}`);
  }
  return doc;
}

describe("storyboard model", () => {
  it("keeps a shot's image and clip when it moves", () => {
    const doc = moveShot(boardWithClips(["a", "b"]), "b", -1);
    assert.deepEqual(
      doc.shots.map((shot) => [shot.id, shot.still?.assetId, shot.video?.assetId]),
      [
        ["b", "still-b", "video-b"],
        ["a", "still-a", "video-a"],
      ],
    );
  });

  it("clears the approval of a shot whose image is made again, and marks its clip out of date", () => {
    let doc = startStill(boardWithClips(["a"]), "a", "still-gen-a2");
    assert.equal(doc.shots[0].approved, false);
    doc = finishJob(doc, "still-gen-a2", "still-a2");
    doc = toggleApproved(doc, "a");
    // The old clip started from the old image, so it is neither sent nor kept as done.
    assert.deepEqual(timelineClips(doc), []);
    assert.deepEqual(shotsReadyForVideo(doc).map((shot) => shot.id), ["a"]);
  });

  it("makes clips only for approved shots whose clip is missing or out of date", () => {
    let doc = boardWithClips(["done"]);
    doc = addShot(doc, "approved");
    doc = startStill(doc, "approved", "g1");
    doc = finishJob(doc, "g1", "s1");
    doc = toggleApproved(doc, "approved");
    doc = addShot(doc, "unapproved");
    doc = startStill(doc, "unapproved", "g2");
    doc = finishJob(doc, "g2", "s2");
    doc = addShot(doc, "running");
    doc = startStill(doc, "running", "g3");
    assert.deepEqual(shotsReadyForVideo(doc).map((shot) => shot.id), ["approved"]);
  });

  it("makes images only for described shots that have none", () => {
    let doc = boardWithClips(["done"]);
    doc = addShot(doc, "blank");
    doc = addShot(doc, "new");
    doc = editShot(doc, "new", { description: "She opens the door." });
    assert.deepEqual(shotsNeedingStill(doc).map((shot) => shot.id), ["new"]);
  });

  it("lays the clips in shot order, not in the order they finished", () => {
    let doc = emptyStoryboard();
    for (const id of ["a", "b", "c"]) {
      doc = addShot(doc, id);
      doc = startStill(doc, id, `sg-${id}`);
      doc = finishJob(doc, `sg-${id}`, `s-${id}`);
      doc = toggleApproved(doc, id);
      doc = startVideo(doc, id, `vg-${id}`);
    }
    for (const id of ["c", "a", "b"]) doc = finishJob(doc, `vg-${id}`, `v-${id}`);
    assert.deepEqual(
      timelineClips(doc).map((clip) => clip.assetId),
      ["v-a", "v-b", "v-c"],
    );
  });

  it("opens an empty storyboard from saved data it cannot read", () => {
    for (const saved of [null, "not json", "{}", JSON.stringify({ version: 2, shots: [] })]) {
      assert.deepEqual(parseStoryboardDoc(saved), emptyStoryboard());
    }
    const saved = boardWithClips(["a"]);
    assert.deepEqual(parseStoryboardDoc(JSON.stringify(saved)), saved);
  });

  it("asks Ingredients for a still, never a clip", () => {
    let doc = addIngredient(emptyStoryboard(), "elise");
    doc = editIngredient(doc, "elise", { images: [{ assetId: "face" }] });
    doc = addShot(doc, "a");
    doc = editShot(doc, "a", { description: "She waves." });
    const body = toStillCreateBody(doc, doc.shots[0], "");
    assert.equal(body.params.output, "still");
    assert.deepEqual(body.inputs.images, [{ assetId: "face" }]);
    assert.match(body.params.prompt, /Generated video: She waves\./);
  });
  it("opens a storyboard saved with one set of character photos, as one ingredient", () => {
    const saved = JSON.stringify({
      version: 1,
      characterImages: [{ assetId: "face" }],
      characterDescription: "Elise, freckles.",
      style: "",
      aspectRatio: "16:9",
      resolution: "720p",
      shots: [{ id: "a", description: "She waves.", duration: 5, still: null, approved: false, video: null }],
      projectId: null,
    });
    const doc = parseStoryboardDoc(saved);
    assert.deepEqual(doc.ingredients, [
      {
        id: LEGACY_INGREDIENT_ID,
        name: "Character",
        description: "Elise, freckles.",
        images: [{ assetId: "face" }],
        turnaround: null,
      },
    ]);
    // The old shot keeps its photos and gets the default settings.
    assert.deepEqual(shotImages(doc, doc.shots[0]), [{ assetId: "face" }]);
    assert.equal(doc.shots[0].clipModel, "ltx-2.5-fast");
  });

  it("leaves unticked ingredients out of a shot and never sends more than ten photos", () => {
    let doc = emptyStoryboard();
    for (const id of ["elise", "marc"]) {
      doc = addIngredient(doc, id);
      doc = editIngredient(doc, id, {
        images: Array.from({ length: 6 }, (_, index) => ({ assetId: `${id}-${index}` })),
      });
    }
    doc = addShot(doc, "a");
    assert.equal(shotImages(doc, doc.shots[0]).length, 10);
    doc = toggleShotIngredient(doc, "a", "marc");
    assert.deepEqual(
      shotImages(doc, doc.shots[0]).map(({ assetId }) => assetId),
      ["elise-0", "elise-1", "elise-2", "elise-3", "elise-4", "elise-5"],
    );
  });

  it("runs a shot's effects in order, each on the output of the one before", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["deblur", "upscale-4k"]);
    assert.deepEqual(effectsReadyToRun(doc), [
      { shotId: "a", index: 0, effectId: "deblur", inputAssetId: "video-a" },
    ]);
    doc = startEffect(doc, "a", 0, "fx-gen-1", "video-a");
    // The second effect waits for the first one's output.
    assert.deepEqual(effectsReadyToRun(doc), []);
    doc = finishJob(doc, "fx-gen-1", "fx-1");
    assert.deepEqual(effectsReadyToRun(doc), [
      { shotId: "a", index: 1, effectId: "upscale-4k", inputAssetId: "fx-1" },
    ]);
  });

  it("runs the effects again on a new clip", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["deblur"]);
    doc = startEffect(doc, "a", 0, "fx-gen-1", "video-a");
    doc = finishJob(doc, "fx-gen-1", "fx-1");
    doc = startVideo(doc, "a", "video-gen-a2");
    doc = finishJob(doc, "video-gen-a2", "video-a2");
    assert.deepEqual(effectsReadyToRun(doc), [
      { shotId: "a", index: 0, effectId: "deblur", inputAssetId: "video-a2" },
    ]);
  });

  it("sends the last effect's clip, or the HDR version made from it, to the timeline", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["deblur"]);
    // Effects not finished: nothing to send yet, not the raw clip.
    assert.deepEqual(timelineClips(doc), []);
    doc = startEffect(doc, "a", 0, "fx-gen-1", "video-a");
    doc = finishJob(doc, "fx-gen-1", "fx-1");
    assert.deepEqual(timelineClips(doc).map((clip) => clip.assetId), ["fx-1"]);
    doc = setHdr(doc, "a", "fx-1", "hdr-1");
    assert.deepEqual(timelineClips(doc).map((clip) => [clip.assetId, clip.ownAsset]), [["hdr-1", true]]);
    // A newer final clip makes the HDR version out of date.
    doc = startEffect(doc, "a", 0, "fx-gen-2", "video-a");
    doc = finishJob(doc, "fx-gen-2", "fx-2");
    assert.deepEqual(timelineClips(doc).map((clip) => [clip.assetId, clip.ownAsset]), [["fx-2", false]]);
  });

  it("prefers the finished version, and finishes again after a new clip", () => {
    let doc = boardWithClips(["a", "b"]);
    assert.deepEqual(shotsNeedingFinish(doc).map((shot) => shot.id), ["a", "b"]);
    doc = setHdr(doc, "a", "video-a", "hdr-a");
    doc = setFinished(doc, "a", "video-a", "finished-a");
    assert.deepEqual(shotsNeedingFinish(doc).map((shot) => shot.id), ["b"]);
    assert.deepEqual(
      timelineClips(doc).map((clip) => [clip.assetId, clip.ownAsset]),
      [["finished-a", true], ["video-b", false]],
    );
    doc = startVideo(doc, "a", "video-gen-a2");
    doc = finishJob(doc, "video-gen-a2", "video-a2");
    assert.deepEqual(shotsNeedingFinish(doc).map((shot) => shot.id), ["a", "b"]);
    assert.equal(timelineClips(doc)[0]?.assetId, "video-a2");
  });

  it("reads an older saved storyboard with the default finish settings", () => {
    const { finish: _finish, ...older } = emptyStoryboard();
    const doc = parseStoryboardDoc(JSON.stringify(older));
    assert.deepEqual(doc.finish, { interpolate: true, upscale: 2, hdr10: true, model: "realesrgan-x4plus", grain: 0 });
  });

  it("marks a clip that ends on the next shot out of date when that shot's image changes", () => {
    let doc = boardWithClips(["a", "b"]);
    doc = editShot(doc, "a", { endOnNextShot: true });
    doc = startVideo(doc, "a", "video-gen-a2");
    doc = finishJob(doc, "video-gen-a2", "video-a2");
    assert.equal(isVideoStale(doc.shots[0], doc), false);
    doc = startStill(doc, "b", "still-gen-b2");
    doc = finishJob(doc, "still-gen-b2", "still-b2");
    assert.equal(isVideoStale(doc.shots[0], doc), true);
  });

  it("picks the clip route from the shot: plain, stacked LoRAs, or a voice", () => {
    const style: StoryboardShotLora = {
      source: "catalog",
      id: "claymation-style",
      name: "Claymation",
      scale: 1,
      onImage: true,
      trigger: "",
    };
    const dolly: StoryboardShotLora = { ...style, id: "dolly-in", name: "Dolly In", onImage: false };
    let doc = boardWithClips(["a", "b"]);
    doc = addIngredient(doc, "elise");
    doc = editIngredient(doc, "elise", { images: [{ assetId: "face" }] });
    assert.equal(toClipRequest(doc, doc.shots[0]).kind, "image-to-video");

    doc = editShot(doc, "a", { loras: [style, dolly], endOnNextShot: true });
    const stacked = toClipRequest(doc, doc.shots[0]);
    assert.equal(stacked.kind, "multi-lora");
    assert.deepEqual(stacked.body.inputs.endFrame, { assetId: "still-b" });
    // Only the LoRAs ticked "Image too" shape the still.
    assert.deepEqual(toStillCreateBody(doc, doc.shots[0], "").params.extraLoras, [
      { catalogId: "claymation-style", scale: 1 },
    ]);

    doc = editShot(doc, "a", { voice: { assetId: "speech" } });
    const voiced = toClipRequest(doc, doc.shots[0]);
    assert.equal(voiced.kind, "audio-to-video");
    assert.deepEqual(voiced.body.inputs, { audio: { assetId: "speech" }, startFrame: { assetId: "still-a" } });
  });
  it("makes a clip from the ingredients: their photos and the still guide it, ten panels at most", () => {
    let doc = boardWithClips(["a", "b"]);
    doc = editShot(doc, "a", { clipFromIngredients: true, endOnNextShot: true, duration: 5 });
    assert.throws(() => toClipRequest(doc, doc.shots[0]), /needs the shot's photos/);

    doc = addIngredient(doc, "elise");
    const photos = Array.from({ length: 12 }, (_, index) => ({ assetId: `photo-${index}` }));
    doc = editIngredient(doc, "elise", { images: photos });
    const request = toClipRequest(doc, doc.shots[0], "variant-1");
    assert.equal(request.kind, "ingredients");
    if (request.kind !== "ingredients") return;
    const panels = request.body.inputs.images.map(({ assetId }) => assetId);
    assert.equal(panels.length, 10);
    assert.equal(panels.at(-1), "still-a");
    assert.equal(request.body.params.output, "video");
    assert.equal(request.body.params.duration, 5);
    assert.equal(request.body.params.variantId, "variant-1");
    // An Ingredients clip does not end on the next shot's image.
    assert.equal(clipFrames(doc, doc.shots[0]).end, null);

    doc = editShot(doc, "a", { voice: { assetId: "speech" } });
    assert.equal(toClipRequest(doc, doc.shots[0]).kind, "audio-to-video");
  });

  it("takes the views along the turnaround clip, the last one on its final frame", () => {
    assert.deepEqual(turnaroundTimes(3, 5), [1.67, 3.33, null]);
    assert.deepEqual(turnaroundTimes(1, 5), [null]);
  });

  it("adds the views to the ingredient's photos once, within ten, and ignores a replaced run", () => {
    let doc = addIngredient(emptyStoryboard(), "elise");
    const photos = Array.from({ length: 8 }, (_, index) => ({ assetId: `photo-${index}` }));
    doc = editIngredient(doc, "elise", { images: photos });
    doc = startTurnaround(doc, "elise", "turn-1", "photo-0", 2);
    doc = startTurnaround(doc, "elise", "turn-2", "photo-0", 2);
    // The first run was replaced: its views are not added.
    assert.equal(addTurnaroundViews(doc, "elise", "turn-1", ["old-1"]), doc);

    doc = addTurnaroundViews(doc, "elise", "turn-2", ["photo-1", "view-1", "view-2", "view-3"]);
    const ingredient = doc.ingredients[0];
    assert.deepEqual(
      ingredient.images.map(({ assetId }) => assetId),
      [...photos.map(({ assetId }) => assetId), "view-1", "view-2"],
    );
    assert.equal(ingredient.turnaround?.done, true);
  });

  it("waits for a turnaround clip, then hands it over once for its views", () => {
    let doc = addIngredient(emptyStoryboard(), "elise");
    doc = editIngredient(doc, "elise", { images: [{ assetId: "face" }] });
    doc = startTurnaround(doc, "elise", "turn-1", "face", 3);
    assert.deepEqual(turnaroundsToExtract(doc), []);
    assert.deepEqual(trackedGenerationIds(doc), ["turn-1"]);

    doc = finishJob(doc, "turn-1", "turn-clip");
    assert.deepEqual(turnaroundsToExtract(doc), [
      { ingredientId: "elise", generationId: "turn-1", assetId: "turn-clip", views: 3 },
    ]);
    doc = addTurnaroundViews(doc, "elise", "turn-1", ["v1", "v2", "v3"]);
    assert.deepEqual(turnaroundsToExtract(doc), []);
    assert.deepEqual(trackedGenerationIds(doc), []);
  });

  it("keeps an effect's words when the chain is reordered, and runs again from the one edited", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["water-simulation", "deblur", "upscale-4k"]);
    doc = editEffectStep(doc, "a", 0, { text: "Heavy rain." });
    doc = startEffect(doc, "a", 0, "fx-gen-1", "video-a");
    doc = finishJob(doc, "fx-gen-1", "fx-1");
    doc = startEffect(doc, "a", 1, "fx-gen-2", "fx-1");
    doc = finishJob(doc, "fx-gen-2", "fx-2");

    // Editing the second step keeps the first run and clears the second and third.
    const edited = editEffectStep(doc, "a", 1, { text: "Crisp." });
    assert.deepEqual(
      edited.shots[0].effects.map((step) => step.job?.generationId ?? null),
      ["fx-gen-1", null, null],
    );

    const reordered = setEffects(doc, "a", ["deblur", "water-simulation", "upscale-4k"]);
    const water = reordered.shots[0].effects[1];
    assert.equal(water.effectId, "water-simulation");
    assert.equal(water.text, "Heavy rain.");
    assert.equal(water.job, null);
  });

  it("sends Extend, Retake, Water and 4K to the route and settings each needs", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["extend-start", "retake", "water-simulation", "upscale-4k"]);
    doc = editEffectStep(doc, "a", 0, { seconds: 40, text: "She walks in." });
    doc = editEffectStep(doc, "a", 1, { start: 1.5, seconds: 3 });
    const shot = doc.shots[0];
    const request = (index: number) => toEffectRequest(doc, shot, shot.effects[index], "clip", null);

    const extend = request(0);
    assert.equal(extend.kind, "extend");
    if (extend.kind === "extend") {
      assert.equal(extend.body.params.mode, "start");
      // Extend adds at most 20 seconds.
      assert.equal(extend.body.params.duration, 20);
      assert.match(extend.body.params.prompt ?? "", /^She walks in\./);
    }
    const retake = request(1);
    assert.equal(retake.kind, "retake");
    if (retake.kind === "retake") {
      assert.equal(retake.body.params.startTime, 1.5);
      assert.equal(retake.body.params.duration, 3);
    }
    const water = request(2);
    assert.equal(water.kind, "ic-lora");
    if (water.kind === "ic-lora") {
      assert.equal(water.recipeId, "water-simulation");
      // Nothing written: a light rain rather than an empty prompt.
      assert.match(water.body.params.prompt ?? "", /rain/);
    }
    const upscale = request(3);
    assert.equal(upscale.kind, "ic-lora");
    if (upscale.kind === "ic-lora") {
      assert.equal(upscale.recipeId, "refine-details");
      assert.equal(upscale.body.params.resolution, "2160p");
    }
  });
  it("films a new camera angle with the adapter's own phrase, and widens with the room of each side", () => {
    let doc = setEffects(boardWithClips(["a"]), "a", ["camera-angle", "outpaint"]);
    doc = editEffectStep(doc, "a", 0, {
      angle: { azimuth: "slightly to the left", elevation: "higher", distance: "closer" },
    });
    doc = editEffectStep(doc, "a", 1, { room: { left: 0, right: 0.25, top: 0.1, bottom: 0 } });
    const shot = doc.shots[0];

    const angle = toEffectRequest(doc, shot, shot.effects[0], "clip", null);
    assert.equal(angle.kind, "ic-lora");
    if (angle.kind === "ic-lora") {
      assert.equal(angle.recipeId, "crossview-prompt");
      assert.equal(
        angle.body.params.prompt,
        "crossview. new camera angle: slightly to the left, higher, closer.",
      );
      // Not rewritten: the adapter only knows this phrase.
      assert.equal(angle.body.params.promptProvenance, "enhanced");
    }
    const widen = toEffectRequest(doc, shot, shot.effects[1], "clip", null);
    assert.equal(widen.kind, "ic-lora");
    if (widen.kind === "ic-lora") {
      assert.equal(widen.recipeId, "outpainting");
      assert.deepEqual(widen.body.params.outpaint, { left: 0, right: 0.25, top: 0.1, bottom: 0 });
      // Nothing written: the model continues the scene.
      assert.equal(widen.body.params.prompt, "");
    }
  });

  it("asks for a visible face unless the shot hides it", () => {
    let doc = addShot(emptyStoryboard(), "a");
    doc = { ...doc, style: "Grey dawn" };
    doc = editShot(doc, "a", { description: "He walks away down the pier" });
    assert.match(stillPrompt(doc, doc.shots[0]), /Grey dawn The character's face is clearly visible\.$/);
    doc = editShot(doc, "a", { showFace: false });
    assert.match(stillPrompt(doc, doc.shots[0]), /He walks away down the pier Grey dawn$/);
  });

  it("opens the storyboard an MCP manifest makes", () => {
    const doc = parseStoryboardDoc(JSON.stringify(manifestExample.doc));
    assert.deepEqual(
      doc.shots.map((shot) => [shot.id, shot.duration, shot.ingredientIds, shot.showFace, shot.cameraMotion]),
      [
        ["02", 8, ["gardien"], true, "none"],
        ["03", 5, ["gardien", "cave"], false, "dolly_in"],
      ],
    );
    assert.deepEqual(
      doc.ingredients.map((ingredient) => ingredient.images.length),
      [2, 0],
    );
    const inbox = readStoryboardInbox({ title: "Le Gardien du Phare", doc: manifestExample.doc });
    assert.equal(inbox?.title, "Le Gardien du Phare");
    assert.equal(inbox?.doc.shots.length, 2);
  });

  it("brings an MCP update's runs into the open shots and keeps their words", () => {
    const open = parseStoryboardDoc(JSON.stringify(manifestExample.doc));
    const edited = { ...open, shots: open.shots.map((shot) => ({ ...shot, description: `${shot.id}: my words` })) };
    const update = parseStoryboardDoc(JSON.stringify(manifestExample.doc_with_runs));
    const inbox = readStoryboardInbox({ title: "Le Gardien du Phare", doc: manifestExample.doc_with_runs, mode: "update" });
    assert.equal(inbox?.mode, "update");

    const { doc, changed } = mergeStoryboardRuns(edited, update);

    assert.equal(changed, 2);
    assert.deepEqual(
      doc.shots.map((shot) => shot.description),
      ["02: my words", "03: my words"],
    );
    assert.deepEqual(doc.shots[0].still, update.shots[0].still);
    assert.equal(doc.shots[1].approved, true);
    assert.deepEqual(doc.shots[1].video, update.shots[1].video);
    assert.equal(doc.shots[1].effects[0].job?.generationId, "gen-retake-03");
    // Nothing new: the same doc comes back.
    assert.equal(mergeStoryboardRuns(doc, update).changed, 0);
    assert.equal(readStoryboardInbox({ doc: manifestExample.doc })?.mode, "replace");
  });

  it("brings the finished clip an MCP update sends, which the timeline then takes", () => {
    const open = boardWithClips(["a"]);
    const clip = open.shots[0].video?.assetId ?? "";
    const update = { ...open, shots: open.shots.map((shot) => ({ ...shot, finished: { fromAssetId: clip, assetId: "4k" } })) };

    const { doc, changed } = mergeStoryboardRuns(open, update);

    assert.equal(changed, 1);
    assert.equal(timelineClips(doc)[0].assetId, "4k");
    assert.equal(timelineClips(doc)[0].ownAsset, true);
    // An update without one keeps the finished clip the board has.
    const plain = { ...open, shots: open.shots.map((shot) => ({ ...shot, finished: null })) };
    assert.equal(mergeStoryboardRuns(doc, plain).doc.shots[0].finished?.assetId, "4k");
  });

  it("opens the images, clip and effect runs an MCP storyboard brings", () => {
    const doc = parseStoryboardDoc(JSON.stringify(manifestExample.doc_with_runs));
    const [first, second] = doc.shots;
    assert.deepEqual(first.still, { generationId: "gen-image-02", assetId: "asset-3" });
    assert.equal(first.approved, false);
    assert.equal(second.approved, true);
    assert.deepEqual([first.resolution, second.resolution], [null, "1080p"]);
    // The clip starts on the approved still, so it is not out of date.
    assert.equal(second.video?.fromStillAssetId, second.still?.assetId);
    assert.deepEqual(
      second.effects.map((step) => [step.effectId, step.seconds, step.start, step.job?.fromAssetId ?? null]),
      [
        ["retake", 3, 1, "asset-5"],
        ["upscale-4k", 4, 0, null],
      ],
    );
  });

  it("opens effect steps saved before their words, timing, angle and room existed", () => {
    const doc = setEffects(boardWithClips(["a"]), "a", ["deblur"]);
    const saved = JSON.parse(JSON.stringify(doc)) as { shots: { effects: Record<string, unknown>[] }[] };
    saved.shots[0].effects = [{ effectId: "deblur", job: null }];
    const step = parseStoryboardDoc(JSON.stringify(saved)).shots[0].effects[0];
    assert.equal(step.effectId, "deblur");
    assert.equal(step.text, "");
    assert.deepEqual(step.angle, { azimuth: "to the right", elevation: "same height", distance: "same distance" });
    assert.deepEqual(step.room, { left: 0.15, right: 0.15, top: 0, bottom: 0 });
  });

  it("makes the 1088p image at 1080p, and its audio-to-video clip at 1080p", () => {
    assert.equal(imageResolution("1088p"), "1080p");
    assert.equal(imageResolution("2160p"), "1080p");
    assert.equal(imageResolution("720p"), "720p");
    assert.equal(audioClipResolution("1088p"), "1080p");
    assert.equal(audioClipResolution("2160p"), "2160p");
  });
});
