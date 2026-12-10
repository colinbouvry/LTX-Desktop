import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { useEffect, useMemo, useRef, useState } from "react";

import { useIcLoras } from "@/hooks/use-catalog";

import type { components } from "@/generated/backend-openapi";

import { useCreateAudioToVideo } from "../../hooks/useCreateAudioToVideo";
import { useCreateFeatureGeneration } from "../../hooks/useCreateFeatureGeneration";
import { useCreateIcLoraRecipe } from "../../hooks/useCreateIcLoraRecipe";
import { useCreateImageToVideo } from "../../hooks/useCreateImageToVideo";
import { useGenerationDetails } from "../../hooks/useGenerationDetail";
import { useVideoGenerationModelSpecs } from "../../hooks/useVideoGenerationModelSpecs";
import { isInFlightGeneration, type Generation } from "../../lib/resultsFeedModel";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import { useStoryboardStore } from "../../stores/storyboardStore";
import { CatalogInstallPreflight, type CatalogGenerateControls } from "../Feature/CatalogInstallPreflight";
import formStyles from "../Feature/FeatureFormView.module.scss";
import { icLoraVariantId } from "../Feature/definitions/icLoraNormalize";
import { unwrapApiResult } from "../../lib/unwrapApiResult";
import { IngredientsPanel } from "./IngredientsPanel";
import { ShotCard } from "./ShotCard";
import { useStoryboardCatalogs } from "./storyboardCatalogs";
import { useConfirmStoryboardAction } from "./useConfirmStoryboardAction";
import {
  STORYBOARD_ASPECT_RATIOS,
  STORYBOARD_FINISH_MODELS,
  STORYBOARD_RESOLUTIONS,
  STORYBOARD_RESOLUTION_LABELS,
  effectsReadyToRun,
  finalClip,
  readStoryboardInbox,
  shotImages,
  shotsNeedingFinish,
  shotsNeedingHdr,
  shotsNeedingStill,
  shotsReadyForVideo,
  timelineClips,
  trackedGenerationIds,
  turnaroundTimes,
  turnaroundsToExtract,
  type StoryboardAspectRatio,
  type StoryboardFinishSettings,
  type StoryboardResolution,
  type StoryboardShot,
} from "./storyboardModel";
import {
  STORYBOARD_MODEL,
  toClipRequest,
  toEffectRequest,
  toStillCreateBody,
  type EffectRequest,
  toTurnaroundCreateBody,
} from "./storyboardRequests";
import styles from "./Storyboard.module.scss";

type CreateMultiLoraRequest = components["schemas"]["CreateMultiLoraRequest"];

function useCreateMultiLora() {
  return useCreateFeatureGeneration((api, body: CreateMultiLoraRequest) => api.createMultiLora(body));
}

/** One step of a shot's effect chain, on the route it needs. */
function useCreateEffect() {
  return useCreateFeatureGeneration((api, request: EffectRequest) =>
    request.kind === "extend"
      ? api.createExtend(request.body)
      : request.kind === "retake"
        ? api.createRetake(request.body)
        : api.createIcLoraRecipe(request.recipeId, request.body),
  );
}

function errorText(error: unknown): string {
  return error instanceof Error && error.message.trim() ? error.message : "Something went wrong.";
}

/** Copies each finished still or clip into the board, so it survives a restart without polling. */
function useRecordFinishedJobs(generations: (Generation | undefined)[]) {
  const finishJob = useStoryboardStore((state) => state.finishJob);
  useEffect(() => {
    for (const generation of generations) {
      const output = generation?.status === "succeeded" ? generation.outputs[0] : undefined;
      if (generation && output) finishJob(generation.id, output.id);
    }
  }, [generations, finishJob]);
}

/** How often the open screen looks for something the MCP server sent. */
const INBOX_POLL_MS = 4000;

/**
 * Takes what the MCP server sent: on opening, when the window comes back, and every few
 * seconds while the screen is open. A full storyboard ("replace") opens after asking; an
 * update only brings its images, clips and effect runs into the open shots, without asking.
 * The inbox is emptied as soon as it is read, whatever the answer: a second look must not
 * ask again, and "Cancel" means keeping the current storyboard.
 */
function useStoryboardInbox() {
  const runtime = useExploreRuntime();
  const confirm = useConfirmStoryboardAction();
  const reading = useRef(false);
  useEffect(() => {
    const check = async () => {
      if (reading.current) return;
      reading.current = true;
      try {
        const result = await runtime.api.getStoryboardInbox();
        if (!result.ok || result.data == null) return;
        await runtime.api.clearStoryboardInbox();
        const inbox = readStoryboardInbox(result.data);
        if (!inbox) return;
        if (inbox.mode === "update") {
          useStoryboardStore.getState().mergeRuns(inbox.doc);
          return;
        }
        const count = inbox.doc.shots.length;
        confirm(
          {
            title: "Open the storyboard sent by Claude?",
            description: `Replace the current storyboard with "${inbox.title}" (${count} ${count === 1 ? "shot" : "shots"})?`,
            confirmLabel: "Replace",
          },
          () => useStoryboardStore.getState().replace(inbox.doc),
        );
      } finally {
        reading.current = false;
      }
    };
    void check();
    window.addEventListener("focus", check);
    const poll = window.setInterval(() => void check(), INBOX_POLL_MS);
    return () => {
      window.removeEventListener("focus", check);
      window.clearInterval(poll);
    };
  }, [runtime.api, confirm]);
}

function StoryboardBoard({ controls }: { controls: CatalogGenerateControls }) {
  const runtime = useExploreRuntime();
  const confirm = useConfirmStoryboardAction();
  const doc = useStoryboardStore((state) => state.doc);
  const store = useStoryboardStore.getState;
  const specsQuery = useVideoGenerationModelSpecs();
  const { icLoras } = useIcLoras(true, runtime.api);
  const supportedModels = icLoras.find((entry) => entry.ic_lora.id === "ingredients")?.ic_lora
    .supported_models;
  const createStill = useCreateIcLoraRecipe("ingredients");
  const createVideo = useCreateImageToVideo();
  const createMultiLora = useCreateMultiLora();
  const createVoiceClip = useCreateAudioToVideo();
  const createEffect = useCreateEffect();
  const catalogs = useStoryboardCatalogs();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [effectTick, setEffectTick] = useState(0);

  useStoryboardInbox();
  const trackedIds = useMemo(() => trackedGenerationIds(doc), [doc]);
  const generations = useGenerationDetails(trackedIds);
  useRecordFinishedJobs(generations);
  const generationById = useMemo(() => {
    const byId = new Map<string, Generation>();
    for (const generation of generations) if (generation) byId.set(generation.id, generation);
    return byId;
  }, [generations]);

  const variantId = icLoraVariantId(
    { model: STORYBOARD_MODEL, variant: "" },
    { specs: specsQuery.data, catalogVariants: controls.variants, supportedModels },
  );
  const hasCharacter = doc.shots.some((shot) => shotImages(doc, shot).length > 0);
  const pendingStills = shotsNeedingStill(doc).filter((shot) => shotImages(doc, shot).length > 0);
  const readyVideos = shotsReadyForVideo(doc);
  const clips = timelineClips(doc);

  /** Runs one batch of creates at a time; the queue runs them one after another on the GPU. */
  async function runBatch(work: () => Promise<void>) {
    setBusy(true);
    setError(null);
    try {
      await work();
    } catch (caught) {
      setError(errorText(caught));
    } finally {
      setBusy(false);
    }
  }

  function generateStills(shots: StoryboardShot[]) {
    if (shots.length === 0) return;
    controls.interceptGenerate(() => {
      void runBatch(async () => {
        for (const shot of shots) {
          const generation = await createStill.mutateAsync(
            toStillCreateBody(store().doc, shot, variantId),
          );
          store().startStill(shot.id, generation.id);
        }
      });
    });
  }

  function generateVideos(shots: StoryboardShot[]) {
    if (shots.length === 0) return;
    void runBatch(async () => {
      for (const shot of shots) {
        // Read the shot again: its still may have changed while earlier creates ran.
        const current = store().doc.shots.find((candidate) => candidate.id === shot.id);
        if (!current) continue;
        const request = toClipRequest(store().doc, current, variantId);
        const generation =
          request.kind === "audio-to-video"
            ? await createVoiceClip.mutateAsync(request.body)
            : request.kind === "multi-lora"
              ? await createMultiLora.mutateAsync(request.body)
              : request.kind === "ingredients"
                ? await createStill.mutateAsync(request.body)
                : await createVideo.mutateAsync(request.body);
        store().startVideo(current.id, generation.id);
      }
    });
  }

  // Effects start on their own once their input is ready: the clip, or the effect before.
  // One create at a time; a key is never sent twice, so a re-render cannot queue it again.
  const startedEffects = useRef(new Set<string>());
  const effectRunning = useRef(false);
  const effectsReady = useMemo(() => effectsReadyToRun(doc), [doc]);
  useEffect(() => {
    if (effectRunning.current) return;
    const next = effectsReady.find((step) => {
      const option = catalogs.effects.find((candidate) => candidate.id === step.effectId);
      return (
        option?.downloaded === true &&
        !startedEffects.current.has(`${step.shotId}:${step.index}:${step.inputAssetId}`)
      );
    });
    if (!next) return;
    const key = `${next.shotId}:${next.index}:${next.inputAssetId}`;
    const option = catalogs.effects.find((candidate) => candidate.id === next.effectId);
    const shot = store().doc.shots.find((candidate) => candidate.id === next.shotId);
    const step = shot?.effects[next.index];
    if (!shot || !option || !step) return;
    startedEffects.current.add(key);
    effectRunning.current = true;
    void createEffect
      .mutateAsync(toEffectRequest(store().doc, shot, step, next.inputAssetId, option.variantId))
      .then((generation) => {
        store().startEffect(next.shotId, next.index, generation.id, next.inputAssetId);
      })
      .catch((caught: unknown) => setError(errorText(caught)))
      .finally(() => {
        effectRunning.current = false;
        // Look again for the next effect of another shot.
        setEffectTick((tick) => tick + 1);
      });
  }, [effectsReady, catalogs.effects, createEffect, store, effectTick]);

  function retryEffectsFrom(shotId: string, index: number) {
    const shot = store().doc.shots.find((candidate) => candidate.id === shotId);
    if (!shot) return;
    for (const key of [...startedEffects.current]) {
      if (key.startsWith(`${shotId}:`) && Number(key.split(":")[1]) >= index) {
        startedEffects.current.delete(key);
      }
    }
    store().clearEffectsFrom(shotId, index);
  }

  function makeViews(ingredientId: string, sourceAssetId: string, views: number) {
    const ingredient = store().doc.ingredients.find((candidate) => candidate.id === ingredientId);
    if (!ingredient || views < 1) return;
    void runBatch(async () => {
      const generation = await createVideo.mutateAsync(
        toTurnaroundCreateBody(store().doc, ingredient, sourceAssetId),
      );
      store().startTurnaround(ingredientId, generation.id, sourceAssetId, views);
    });
  }

  // A turnaround clip that failed or was cancelled ends its "Making views…" state.
  useEffect(() => {
    for (const ingredient of doc.ingredients) {
      const turnaround = ingredient.turnaround;
      if (!turnaround || turnaround.done) continue;
      const generation = generationById.get(turnaround.generationId);
      if (!generation || isInFlightGeneration(generation) || generation.status === "succeeded") continue;
      store().closeTurnaround(ingredient.id, turnaround.generationId);
      if (generation.status === "failed") setError("Making the views failed. Try again, or try another photo.");
    }
  }, [doc.ingredients, generationById, store]);

  // Once a turnaround clip is done, its views are taken along it and join the photos.
  const extracting = useRef(new Set<string>());
  const pendingViews = useMemo(() => turnaroundsToExtract(doc), [doc]);
  useEffect(() => {
    for (const job of pendingViews) {
      if (extracting.current.has(job.generationId)) continue;
      extracting.current.add(job.generationId);
      void (async () => {
        try {
          const assetIds: string[] = [];
          for (const atSec of turnaroundTimes(job.views)) {
            const frame = unwrapApiResult(await runtime.api.extractFrame(job.assetId, { atSec }));
            assetIds.push(frame.id);
          }
          store().addTurnaroundViews(job.ingredientId, job.generationId, assetIds);
        } catch (caught) {
          store().closeTurnaround(job.ingredientId, job.generationId);
          setError(errorText(caught));
        }
      })();
    }
  }, [pendingViews, runtime.api, store]);

  function sendToTimeline() {
    const send = runtime.sendClipsToTimeline;
    if (!send) return;
    const missing = doc.shots.length - clips.length;
    const proceed = () =>
      void runBatch(async () => {
        const timelineClipsWithAssets = [];
        for (const { shotId, generationId, assetId, ownAsset } of clips) {
          const shot = doc.shots.find((candidate) => candidate.id === shotId);
          // A finished or HDR version is an asset of its own, not the output of a queued run.
          const output = ownAsset
            ? unwrapApiResult(await runtime.api.getAsset(assetId))
            : generationById.get(generationId)?.outputs.find((asset) => asset.id === assetId);
          if (!shot || !output) throw new Error("A clip is still loading. Try again in a moment.");
          timelineClipsWithAssets.push({ asset: output, prompt: shot.description });
        }
        const projectId = await send({
          clips: timelineClipsWithAssets,
          projectId: doc.projectId,
          projectName: "Storyboard",
          timelineName: "Storyboard",
        });
        store().update({ projectId });
      });
    if (missing > 0) {
      confirm(
        {
          title: "Some shots have no clip yet",
          description: `${missing} shot${missing > 1 ? "s have" : " has"} no finished clip. Send the other ${clips.length}?`,
          confirmLabel: "Send",
        },
        proceed,
      );
      return;
    }
    proceed();
  }

  // HDR runs outside the queue: one clip at a time, and only when the GPU is free.
  const [hdrShotId, setHdrShotId] = useState<string | null>(null);
  const [finishShotId, setFinishShotId] = useState<string | null>(null);
  const hdrPending = shotsNeedingHdr(doc);
  const canMakeHdr = hdrShotId == null && finishShotId == null && !busy;

  function makeHdr(shots: StoryboardShot[]) {
    if (shots.length === 0) return;
    void runBatch(async () => {
      for (const shot of shots) {
        const current = store().doc.shots.find((candidate) => candidate.id === shot.id);
        const clip = current ? finalClip(store().doc, current) : null;
        if (!current || !clip) continue;
        const asset = generationById.get(clip.generationId)?.outputs.find((output) => output.id === clip.assetId);
        if (!asset?.path) throw new Error("HDR needs the clip's file on this computer.");
        setHdrShotId(current.id);
        try {
          const result = await runtime.api.convertToHdr({
            video_path: asset.path,
            seed: 11,
            // Full strength: HDR re-renders finished footage, so drifting from it is a defect.
            conditioning_strength: 1.0,
            high_quality: false,
          });
          if (!result.ok && /already in progress/i.test(result.error.message)) {
            throw new Error("The GPU is busy. Wait for the running generations to finish, then try again.");
          }
          if (!result.ok && /NO_IC_LORA_CAPABLE_LTX_MODEL/.test(`${result.error.code ?? ""} ${result.error.message}`)) {
            // The HDR adapter was trained on LTX 2.3: on 2.5 it renders a black clip.
            throw new Error("HDR needs the LTX 2.3 model. Download it in Settings, then try again.");
          }
          const converted = unwrapApiResult(result);
          if (converted.status !== "complete") return;
          const hdrAsset = unwrapApiResult(await runtime.api.ingestAsset({ path: converted.video_path }));
          store().setHdr(current.id, clip.assetId, hdrAsset.id);
        } finally {
          setHdrShotId(null);
        }
      }
    });
  }

  // Finishing (RIFE, Real-ESRGAN, HDR10) also runs outside the queue, one clip at a time.
  const finishPending = shotsNeedingFinish(doc);
  const canFinish = finishShotId == null && hdrShotId == null && !busy;

  function makeFinish(shots: StoryboardShot[]) {
    if (shots.length === 0) return;
    void runBatch(async () => {
      for (const shot of shots) {
        const current = store().doc.shots.find((candidate) => candidate.id === shot.id);
        const clip = current ? finalClip(store().doc, current) : null;
        if (!current || !clip) continue;
        const asset = generationById.get(clip.generationId)?.outputs.find((output) => output.id === clip.assetId);
        if (!asset?.path) throw new Error("Finishing needs the clip's file on this computer.");
        setFinishShotId(current.id);
        try {
          const settings = store().doc.finish;
          const result = await runtime.api.finishStoryboardClip({
            video_path: asset.path,
            interpolate: settings.interpolate,
            upscale: settings.upscale,
            hdr10: settings.hdr10,
            model: settings.model,
            grain: settings.grain,
          });
          if (!result.ok && /already in progress/i.test(result.error.message)) {
            throw new Error("The GPU is busy. Wait for the running generations to finish, then try again.");
          }
          if (!result.ok && /FINISH_TOOLS_MISSING/.test(`${result.error.code ?? ""} ${result.error.message}`)) {
            throw new Error(
              "Finishing needs rife-ncnn-vulkan and realesrgan-ncnn-vulkan. Put them in C:\\rife and C:\\rife\\realesrgan, or set LTX_RIFE_DIR and LTX_REALESRGAN_DIR.",
            );
          }
          const finished = unwrapApiResult(result);
          const finishedAsset = unwrapApiResult(await runtime.api.ingestAsset({ path: finished.video_path }));
          store().setFinished(current.id, clip.assetId, finishedAsset.id);
        } finally {
          setFinishShotId(null);
        }
      }
    });
  }

  function updateFinish(patch: Partial<StoryboardFinishSettings>) {
    store().update({ finish: { ...store().doc.finish, ...patch } });
  }

  function newStoryboard() {
    confirm(
      {
        title: "Start a new storyboard?",
        description: "The shots and settings of this one are cleared. Images and clips stay in your assets.",
        confirmLabel: "Start over",
      },
      () => store().reset(),
    );
  }

  return (
    <div className={formStyles.formShell}>
      <div className={formStyles.formBody}>
        <div className={formStyles.stepBody}>
          <div className={formStyles.stepControls}>
            <IngredientsPanel
              ingredients={doc.ingredients}
              onAdd={() => store().addIngredient()}
              onEdit={(ingredientId, patch) => store().editIngredient(ingredientId, patch)}
              onRemove={(ingredientId) => store().removeIngredient(ingredientId)}
              canMakeViews={!busy}
              onMakeViews={makeViews}
            />
            <label className={formStyles.field}>
              <Text as="span" variant="body" size="md" className={formStyles.fieldLabel}>
                Style and setting for every shot (optional)
              </Text>
              <textarea
                className={formStyles.textarea}
                value={doc.style}
                placeholder="e.g. Cinematic, warm evening light, a Paris apartment."
                onChange={(event) => store().update({ style: event.target.value })}
              />
            </label>
            <div className={styles.settingsRow}>
              <label className={styles.inlineSetting}>
                <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
                  Aspect ratio
                </Text>
                <select
                  className={styles.select}
                  value={doc.aspectRatio}
                  onChange={(event) =>
                    store().update({ aspectRatio: event.target.value as StoryboardAspectRatio })
                  }
                >
                  {STORYBOARD_ASPECT_RATIOS.map((ratio) => (
                    <option key={ratio} value={ratio}>
                      {ratio}
                    </option>
                  ))}
                </select>
              </label>
              <label className={styles.inlineSetting}>
                <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
                  Resolution
                </Text>
                <select
                  className={styles.select}
                  value={doc.resolution}
                  onChange={(event) =>
                    store().update({ resolution: event.target.value as StoryboardResolution })
                  }
                >
                  {STORYBOARD_RESOLUTIONS.map((resolution) => (
                    <option key={resolution} value={resolution}>
                      {STORYBOARD_RESOLUTION_LABELS[resolution]}
                    </option>
                  ))}
                </select>
              </label>
              <label className={styles.inlineSetting}>
                <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
                  Finish
                </Text>
                <select
                  className={styles.select}
                  value={doc.finish.upscale}
                  onChange={(event) => updateFinish({ upscale: Number(event.target.value) === 1 ? 1 : 2 })}
                >
                  <option value={2}>Twice the size</option>
                  <option value={1}>Same size</option>
                </select>
                <select
                  className={styles.select}
                  value={doc.finish.model}
                  disabled={doc.finish.upscale === 1}
                  onChange={(event) =>
                    updateFinish({ model: event.target.value as StoryboardFinishSettings["model"] })
                  }
                >
                  {STORYBOARD_FINISH_MODELS.map((model) => (
                    <option key={model} value={model}>
                      {model === "realesrgan-x4plus" ? "Photo detail (slow)" : "Smooth (fast)"}
                    </option>
                  ))}
                </select>
              </label>
              <label className={styles.inlineSetting}>
                <input
                  type="checkbox"
                  checked={doc.finish.interpolate}
                  onChange={(event) => updateFinish({ interpolate: event.target.checked })}
                />
                <Text as="span" variant="body" size="sm">
                  Twice the frame rate
                </Text>
              </label>
              <label className={styles.inlineSetting}>
                <input
                  type="checkbox"
                  checked={doc.finish.hdr10}
                  onChange={(event) => updateFinish({ hdr10: event.target.checked })}
                />
                <Text as="span" variant="body" size="sm">
                  HDR10 file
                </Text>
              </label>
              <label className={styles.inlineSetting}>
                <input
                  type="checkbox"
                  checked={doc.finish.grain > 0}
                  onChange={(event) => updateFinish({ grain: event.target.checked ? 6 : 0 })}
                />
                <Text as="span" variant="body" size="sm">
                  Film grain
                </Text>
              </label>
            </div>

            <div className={styles.steps}>
              <Text as="p" variant="body" size="sm" className={styles.hint}>
                1. Write your shots. 2. Make the images and approve the ones you like. 3. Make the
                clips. 4. Send them to a timeline.
              </Text>
              <Button
                appearance="brand"
                hierarchy="primary"
                size="md"
                label={
                  pendingStills.length > 0
                    ? `Make ${pendingStills.length} image${pendingStills.length > 1 ? "s" : ""}`
                    : "Make images"
                }
                isLoading={busy || controls.generateBusy}
                disabled={!hasCharacter || pendingStills.length === 0 || busy || !controls.generateEnabled}
                onClick={() => generateStills(pendingStills)}
              />
              <Button
                appearance="brand"
                hierarchy="primary"
                size="md"
                label={
                  readyVideos.length > 0
                    ? `Make ${readyVideos.length} clip${readyVideos.length > 1 ? "s" : ""}`
                    : "Make clips of approved shots"
                }
                disabled={readyVideos.length === 0 || busy}
                onClick={() => generateVideos(readyVideos)}
              />
              {runtime.sendClipsToTimeline ? (
                <Button
                  appearance="neutral"
                  hierarchy="secondary"
                  size="md"
                  label={
                    hdrShotId != null
                      ? "Making HDR…"
                      : hdrPending.length > 0
                        ? `Make ${hdrPending.length} HDR version${hdrPending.length > 1 ? "s" : ""}`
                        : "Make HDR versions"
                  }
                  isLoading={hdrShotId != null}
                  disabled={hdrPending.length === 0 || !canMakeHdr}
                  onClick={() => makeHdr(hdrPending)}
                />
              ) : null}
              {runtime.sendClipsToTimeline ? (
                <Button
                  appearance="neutral"
                  hierarchy="secondary"
                  size="md"
                  label={
                    finishShotId != null
                      ? "Finishing…"
                      : finishPending.length > 0
                        ? `Finish ${finishPending.length} clip${finishPending.length > 1 ? "s" : ""}`
                        : "Finish clips"
                  }
                  isLoading={finishShotId != null}
                  disabled={finishPending.length === 0 || !canFinish}
                  onClick={() => makeFinish(finishPending)}
                />
              ) : null}
              {runtime.sendClipsToTimeline ? (
                <Button
                  appearance="neutral"
                  hierarchy="primary"
                  size="md"
                  label="Send to timeline"
                  disabled={clips.length === 0 || busy}
                  onClick={sendToTimeline}
                />
              ) : null}
              {!hasCharacter ? (
                <Text as="p" variant="body" size="sm" className={styles.hint}>
                  Add an ingredient with photos (a character, an object, a place) to start.
                </Text>
              ) : null}
              {error ?? controls.actionError ?? catalogs.downloadError ? (
                <Text as="p" variant="body" size="sm" className={formStyles.fieldError}>
                  {error ?? controls.actionError ?? catalogs.downloadError}
                </Text>
              ) : null}
              <Button
                appearance="neutral"
                hierarchy="plain"
                size="sm"
                label="New storyboard"
                disabled={busy}
                onClick={newStoryboard}
              />
            </div>
          </div>

          <div className={formStyles.stepOutput}>
            {doc.shots.length === 0 ? (
              <Text as="p" variant="body" size="md" className={styles.hint}>
                No shots yet. Add your first shot and describe what happens in it.
              </Text>
            ) : null}
            <div className={styles.shotList}>
              {doc.shots.map((shot, index) => (
                <ShotCard
                  key={shot.id}
                  doc={doc}
                  index={index}
                  count={doc.shots.length}
                  shot={shot}
                  catalogs={catalogs}
                  generationById={generationById}
                  canGenerateStill={controls.generateEnabled}
                  busy={busy}
                  onEdit={(patch) => store().editShot(shot.id, patch)}
                  onMove={(offset) => store().moveShot(shot.id, offset)}
                  onDuplicate={() => store().duplicateShot(shot.id)}
                  onRemove={() => store().removeShot(shot.id)}
                  onGenerateStill={() => generateStills([shot])}
                  onOwnStill={(assetId) => store().setOwnStill(shot.id, assetId)}
                  onToggleApproved={() => store().toggleApproved(shot.id)}
                  onGenerateVideo={() => generateVideos([shot])}
                  onSetEffects={(effectIds) => store().setEffects(shot.id, effectIds)}
                  onEditEffect={(effectIndex, patch) => {
                    retryEffectsFrom(shot.id, effectIndex);
                    store().editEffectStep(shot.id, effectIndex, patch);
                  }}
                  onRetryEffectsFrom={(effectIndex) => retryEffectsFrom(shot.id, effectIndex)}
                  onToggleIngredient={(ingredientId) => store().toggleShotIngredient(shot.id, ingredientId)}
                  hdrRunning={hdrShotId === shot.id}
                  canMakeHdr={runtime.sendClipsToTimeline != null && canMakeHdr}
                  onMakeHdr={() => makeHdr([shot])}
                  finishRunning={finishShotId === shot.id}
                  canFinish={runtime.sendClipsToTimeline != null && canFinish}
                  onFinish={() => makeFinish([shot])}
                />
              ))}
            </div>
            <div>
              <Button
                appearance="neutral"
                hierarchy="secondary"
                size="md"
                label="Add shot"
                onClick={() => store().addShot()}
              />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

/** Ingredients makes the stills, so the board waits on the same sign-in and download. */
export function StoryboardScreen() {
  return (
    <CatalogInstallPreflight
      kind="ic-lora"
      catalogId="ingredients"
      title="Storyboard"
      hold={false}
      renderForm={(controls) => <StoryboardBoard controls={controls} />}
    />
  );
}
