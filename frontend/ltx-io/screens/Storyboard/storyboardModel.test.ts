import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  LEGACY_INGREDIENT_ID,
  addIngredient,
  addShot,
  editIngredient,
  editShot,
  effectsReadyToRun,
  emptyStoryboard,
  finishJob,
  isVideoStale,
  moveShot,
  parseStoryboardDoc,
  setEffects,
  setHdr,
  shotImages,
  shotsNeedingStill,
  shotsReadyForVideo,
  startEffect,
  startStill,
  startVideo,
  timelineClips,
  toggleApproved,
  toggleShotIngredient,
  type StoryboardDoc,
  type StoryboardShotLora,
} from "./storyboardModel.ts";
import { toClipRequest, toStillCreateBody } from "./storyboardRequests.ts";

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
      { id: LEGACY_INGREDIENT_ID, name: "Character", description: "Elise, freckles.", images: [{ assetId: "face" }] },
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
    assert.deepEqual(timelineClips(doc).map((clip) => [clip.assetId, clip.hdr]), [["hdr-1", true]]);
    // A newer final clip makes the HDR version out of date.
    doc = startEffect(doc, "a", 0, "fx-gen-2", "video-a");
    doc = finishJob(doc, "fx-gen-2", "fx-2");
    assert.deepEqual(timelineClips(doc).map((clip) => [clip.assetId, clip.hdr]), [["fx-2", false]]);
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
});
