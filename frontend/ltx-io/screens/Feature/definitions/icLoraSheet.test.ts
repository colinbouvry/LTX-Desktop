import assert from "node:assert/strict";
import { describe, it } from "node:test";

import { getIcLoraSheetRecipe } from "../../../../lib/ic-lora-recipes.ts";
import { createIcLoraSheetDefinition } from "./icLoraSheet.ts";
import { specFixture } from "./specFixture.ts";

const definition = createIcLoraSheetDefinition(getIcLoraSheetRecipe("ingredients"));
const context = { specs: specFixture() };
const images = [{ assetId: "c" }, { assetId: "a" }, { assetId: "b" }];

describe("ingredients definition", () => {
  it("restores the images in the saved order, not sorted", () => {
    const restored = definition.fromGeneration(
      {
        params: {
          prompt: "p",
          model: "ltx-2.5-fast",
          aspectRatio: "9:16",
          resolution: "540p",
          duration: 8,
          fps: 25,
          audioMode: "off",
          loras: [{ scale: 1.2, variantId: "" }],
        },
        inputs: { images },
      },
      context,
    );
    assert.deepEqual(restored?.images, images);
    assert.equal(restored?.duration, 8);
    assert.equal(restored?.aspectRatio, "9:16");
  });

  it("sends the images in the list order and no video", () => {
    const body = definition.toCreateBody({ ...definition.defaults, images }, context);
    assert.deepEqual(body.inputs, { images });
  });

  it("sends the lip-sync audio with the images and restores it on reuse", () => {
    const audio = { assetId: "speech" };
    const body = definition.toCreateBody({ ...definition.defaults, images, voice: audio }, context);
    assert.deepEqual(body.inputs, { images, audio });
    const restored = definition.fromGeneration(
      {
        params: {
          prompt: "p",
          model: "ltx-2.5-fast",
          aspectRatio: "16:9",
          resolution: "540p",
          duration: 6,
          fps: 24,
          audioMode: "generated",
          loras: [{ scale: 1.4, variantId: "" }],
        },
        inputs: { images, audio },
      },
      context,
    );
    assert.deepEqual(restored?.voice, audio);
  });

  it("sends the chosen lip sync model only with a voice, and restores it on reuse", () => {
    const withVoice = definition.toCreateBody(
      { ...definition.defaults, images, voice: { assetId: "speech" }, lipSyncModel: "pro" },
      context,
    );
    assert.equal(withVoice.params.lipSyncModel, "pro");
    const withoutVoice = definition.toCreateBody(
      { ...definition.defaults, images, lipSyncModel: "pro" },
      context,
    );
    assert.equal(withoutVoice.params.lipSyncModel, "fast");
    const restored = definition.fromGeneration(
      {
        params: { prompt: "p", model: "ltx-2.5-fast", aspectRatio: "16:9", resolution: "540p", lipSyncModel: "pro" },
        inputs: { images, audio: { assetId: "speech" } },
      },
      context,
    );
    assert.equal(restored?.lipSyncModel, "pro");
  });

  it("shows the lip sync model only with a voice, and blocks Pro below 540p", () => {
    const fieldIds = (values: typeof definition.defaults) =>
      definition.form(values, context).fields.map((field) => field.id);
    assert.ok(!fieldIds({ ...definition.defaults, images }).includes("lipSyncModel"));
    const voiced = { ...definition.defaults, images, voice: { assetId: "speech" } };
    assert.ok(fieldIds(voiced).includes("lipSyncModel"));
    const field = definition
      .form({ ...voiced, resolution: "360p" }, context)
      .fields.find((candidate) => candidate.id === "lipSyncModel");
    assert.ok(field && field.kind === "options");
    const pro = field.options.find((option) => option.value === "pro");
    assert.equal(pro?.disabledReason, "Pro needs 540p or higher.");
  });

  it("restores no audio from a run made without one", () => {
    const restored = definition.fromGeneration(
      {
        params: { prompt: "p", model: "ltx-2.5-fast", aspectRatio: "16:9", resolution: "540p" },
        inputs: { images },
      },
      context,
    );
    assert.equal(restored?.voice, null);
  });

  it("reports prompt-required for a blank prompt even when images are present", () => {
    const issues = definition.validate({ ...definition.defaults, images, prompt: "   " }, context);
    assert.deepEqual(
      issues.map((issue) => issue.id),
      ["prompt-required"],
    );
  });

  it("is not ready with a blank prompt or with no images, so Generate stays off", () => {
    const ready = definition.normalize({ ...definition.defaults, images }, context);
    assert.equal(definition.isReady?.(ready, context), true);
    assert.equal(definition.isReady?.({ ...ready, prompt: "  " }, context), false);
    assert.equal(definition.isReady?.({ ...ready, images: [] }, context), false);
  });
});
