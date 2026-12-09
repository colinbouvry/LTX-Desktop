import assert from "node:assert/strict";
import { describe, it } from "node:test";

import {
  addShot,
  editShot,
  emptyStoryboard,
  finishJob,
  moveShot,
  parseStoryboardDoc,
  shotsNeedingStill,
  shotsReadyForVideo,
  startStill,
  startVideo,
  timelineClips,
  toggleApproved,
  type StoryboardDoc,
} from "./storyboardModel.ts";
import { toStillCreateBody } from "./storyboardRequests.ts";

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
    let doc = { ...emptyStoryboard(), characterImages: [{ assetId: "face" }] };
    doc = addShot(doc, "a");
    doc = editShot(doc, "a", { description: "She waves." });
    const body = toStillCreateBody(doc, doc.shots[0], "");
    assert.equal(body.params.output, "still");
    assert.deepEqual(body.inputs.images, [{ assetId: "face" }]);
    assert.match(body.params.prompt, /Generated video: She waves\./);
  });
});
