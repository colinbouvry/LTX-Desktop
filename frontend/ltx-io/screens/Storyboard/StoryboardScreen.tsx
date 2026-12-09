import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { useEffect, useMemo, useRef, useState } from "react";

import { useIcLoras } from "@/hooks/use-catalog";
import { IC_LORA_SHEET_MAX_IMAGES } from "@/lib/ic-lora-recipes";

import type { components } from "@/generated/backend-openapi";

import { useCreateAudioToVideo } from "../../hooks/useCreateAudioToVideo";
import { useCreateFeatureGeneration } from "../../hooks/useCreateFeatureGeneration";
import { useCreateIcLoraRecipe } from "../../hooks/useCreateIcLoraRecipe";
import { useCreateImageToVideo } from "../../hooks/useCreateImageToVideo";
import { useGenerationDetails } from "../../hooks/useGenerationDetail";
import { useVideoGenerationModelSpecs } from "../../hooks/useVideoGenerationModelSpecs";
import type { Generation } from "../../lib/resultsFeedModel";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import { useStoryboardStore } from "../../stores/storyboardStore";
import { CatalogInstallPreflight, type CatalogGenerateControls } from "../Feature/CatalogInstallPreflight";
import formStyles from "../Feature/FeatureFormView.module.scss";
import { icLoraVariantId } from "../Feature/definitions/icLoraNormalize";
import { ImageAssetsField } from "../Feature/fields/ImageAssetsField";
import { ShotCard } from "./ShotCard";
import { useStoryboardCatalogs } from "./storyboardCatalogs";
import { useConfirmStoryboardAction } from "./useConfirmStoryboardAction";
import {
  STORYBOARD_ASPECT_RATIOS,
  STORYBOARD_RESOLUTIONS,
  effectsReadyToRun,
  shotImages,
  shotsNeedingStill,
  shotsReadyForVideo,
  timelineClips,
  trackedGenerationIds,
  type StoryboardAspectRatio,
  type StoryboardResolution,
  type StoryboardShot,
} from "./storyboardModel";
import {
  STORYBOARD_MODEL,
  toClipRequest,
  toEffectCreateBody,
  toStillCreateBody,
} from "./storyboardRequests";
import styles from "./Storyboard.module.scss";

type CreateMultiLoraRequest = components["schemas"]["CreateMultiLoraRequest"];
type CreateIcLoraRecipeRequest = components["schemas"]["CreateIcLoraRecipeRequest"];

function useCreateMultiLora() {
  return useCreateFeatureGeneration((api, body: CreateMultiLoraRequest) => api.createMultiLora(body));
}

/** An IC-LoRA video effect, by recipe id. */
function useCreateEffect() {
  return useCreateFeatureGeneration(
    (api, { recipeId, body }: { recipeId: string; body: CreateIcLoraRecipeRequest }) =>
      api.createIcLoraRecipe(recipeId, body),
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
  const hasCharacter =
    doc.characterImages.length > 0 || doc.shots.some((shot) => shotImages(doc, shot).length > 0);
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
        const request = toClipRequest(store().doc, current);
        const generation =
          request.kind === "audio-to-video"
            ? await createVoiceClip.mutateAsync(request.body)
            : request.kind === "multi-lora"
              ? await createMultiLora.mutateAsync(request.body)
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
    if (!shot || !option) return;
    startedEffects.current.add(key);
    effectRunning.current = true;
    void createEffect
      .mutateAsync({
        recipeId: next.effectId,
        body: toEffectCreateBody(store().doc, shot, next.effectId, next.inputAssetId, option.variantId),
      })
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

  function sendToTimeline() {
    const send = runtime.sendClipsToTimeline;
    if (!send) return;
    const missing = doc.shots.length - clips.length;
    const proceed = () =>
      void runBatch(async () => {
        const timelineClipsWithAssets = clips.map(({ shotId, generationId, assetId }) => {
          const shot = doc.shots.find((candidate) => candidate.id === shotId);
          const output = generationById
            .get(generationId)
            ?.outputs.find((asset) => asset.id === assetId);
          if (!shot || !output) throw new Error("A clip is still loading. Try again in a moment.");
          return { asset: output, prompt: shot.description };
        });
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
            <ImageAssetsField
              field={{
                id: "characterImages",
                label: "Character photos",
                hint: "Give your character once: face, three-quarter, profile… Every shot keeps them.",
              }}
              value={doc.characterImages}
              maxCount={IC_LORA_SHEET_MAX_IMAGES}
              onChange={(characterImages) =>
                store().update({ characterImages: characterImages.map(({ assetId }) => ({ assetId })) })
              }
            />
            <label className={formStyles.field}>
              <Text as="span" variant="body" size="md" className={formStyles.fieldLabel}>
                Character description (optional)
              </Text>
              <textarea
                className={formStyles.textarea}
                value={doc.characterDescription}
                placeholder="e.g. Elise, a woman in her thirties with short brown hair and a green coat."
                onChange={(event) => store().update({ characterDescription: event.target.value })}
              />
            </label>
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
                      {resolution}
                    </option>
                  ))}
                </select>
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
                  hierarchy="primary"
                  size="md"
                  label="Send to timeline"
                  disabled={clips.length === 0 || busy}
                  onClick={sendToTimeline}
                />
              ) : null}
              {!hasCharacter ? (
                <Text as="p" variant="body" size="sm" className={styles.hint}>
                  Add your character's photos to start.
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
                  onRetryEffectsFrom={(effectIndex) => retryEffectsFrom(shot.id, effectIndex)}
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
