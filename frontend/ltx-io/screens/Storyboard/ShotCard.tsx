import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { ArrowDown, ArrowUp, Copy, Maximize2, Trash2 } from "lucide-react";
import { useState } from "react";

import type { ExploreAsset } from "@/lib/explore-contract";

import { VideoPlayer } from "../../components/VideoView/VideoPlayer";
import { useAsset } from "../../hooks/useAsset";
import { staticFailureNotice } from "../../lib/staticFailureNotices";
import type { Generation } from "../../lib/resultsFeedModel";
import { isInFlightGeneration } from "../../lib/resultsFeedModel";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import { AssetsLightbox } from "../Assets/AssetsLightbox";
import formStyles from "../Feature/FeatureFormView.module.scss";
import { ShotOptions } from "./ShotOptions";
import type { StoryboardCatalogs } from "./storyboardCatalogs";
import {
  STORYBOARD_SHOT_DURATIONS,
  finalClip,
  finishedClip,
  hdrClip,
  isVideoStale,
  shotImages,
  shotIngredients,
  type StoryboardDoc,
  type StoryboardEffectId,
  type StoryboardEffectStep,
  type StoryboardShot,
  type StoryboardShotDuration,
  type StoryboardShotPatch,
} from "./storyboardModel";
import styles from "./Storyboard.module.scss";

type JobView =
  | { kind: "none" }
  | { kind: "running"; label: string }
  | { kind: "failed"; message: string }
  | { kind: "done" };

function jobView(generation: Generation | undefined, hasJob: boolean, runningLabel: string): JobView {
  if (!hasJob) return { kind: "none" };
  if (generation === undefined || isInFlightGeneration(generation)) {
    return { kind: "running", label: generation?.status === "queued" ? "Waiting in queue…" : runningLabel };
  }
  if (generation.status === "succeeded") return { kind: "done" };
  if (generation.status === "cancelled") return { kind: "failed", message: "Cancelled." };
  const notice = staticFailureNotice({
    errorCode: generation.error_code,
    ranOnBet: generation.risk != null,
  });
  return { kind: "failed", message: notice?.body ?? `Failed (${generation.error_code ?? "unknown error"}).` };
}

export function ShotCard({
  doc,
  index,
  count,
  shot,
  catalogs,
  generationById,
  canGenerateStill,
  busy,
  onEdit,
  onMove,
  onDuplicate,
  onRemove,
  onGenerateStill,
  onOwnStill,
  onToggleApproved,
  onGenerateVideo,
  onSetEffects,
  onEditEffect,
  onRetryEffectsFrom,
  onToggleIngredient,
  hdrRunning,
  canMakeHdr,
  onMakeHdr,
  finishRunning,
  canFinish,
  onFinish,
}: {
  doc: StoryboardDoc;
  index: number;
  count: number;
  shot: StoryboardShot;
  catalogs: StoryboardCatalogs;
  generationById: Map<string, Generation>;
  canGenerateStill: boolean;
  busy: boolean;
  onEdit: (patch: StoryboardShotPatch) => void;
  onMove: (offset: -1 | 1) => void;
  onDuplicate: () => void;
  onRemove: () => void;
  onGenerateStill: () => void;
  onOwnStill: (assetId: string) => void;
  onToggleApproved: () => void;
  onGenerateVideo: () => void;
  onSetEffects: (effectIds: StoryboardEffectId[]) => void;
  onEditEffect: (index: number, patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>) => void;
  onRetryEffectsFrom: (index: number) => void;
  onToggleIngredient: (ingredientId: string) => void;
  hdrRunning: boolean;
  canMakeHdr: boolean;
  onMakeHdr: () => void;
  finishRunning: boolean;
  canFinish: boolean;
  onFinish: () => void;
}) {
  const runtime = useExploreRuntime();
  const ownStillId = shot.still != null && shot.still.generationId == null ? shot.still.assetId : null;
  const ownStillQuery = useAsset(ownStillId);
  const stillGeneration =
    shot.still?.generationId != null ? generationById.get(shot.still.generationId) : undefined;
  // The clip shown is the final one: after the effects when they are done.
  const final = finalClip(doc, shot);
  const videoGeneration = shot.video ? generationById.get(shot.video.generationId) : undefined;
  const finalGeneration = final ? generationById.get(final.generationId) : undefined;
  const stillOutput = ownStillId
    ? ownStillQuery.data
    : stillGeneration?.status === "succeeded"
      ? stillGeneration.outputs[0]
      : undefined;
  const videoOutput = finalGeneration?.outputs.find((asset) => asset.id === final?.assetId);
  const still = ownStillId
    ? ({ kind: "done" } as const)
    : jobView(stillGeneration, shot.still != null, "Making the image…");
  const video = jobView(videoGeneration, shot.video != null, "Making the clip…");
  const stillUrl = stillOutput ? runtime.mediaUrlForAsset(stillOutput) : null;
  const videoUrl = videoOutput ? runtime.mediaUrlForAsset(videoOutput) : null;
  // The image and the clip, shown large on a click; the arrows step from one to the other.
  const previewItems = [stillUrl ? stillOutput : undefined, videoUrl ? videoOutput : undefined]
    .filter((asset): asset is ExploreAsset => asset != null)
    .map((asset) => ({ ...asset, in_use: true }));
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const openPreview = (asset: ExploreAsset | undefined) => {
    const index = previewItems.findIndex((item) => item.id === asset?.id);
    if (index >= 0) setPreviewIndex(index);
  };
  const stillRunning = still.kind === "running";
  const videoRunning = video.kind === "running";
  const stale = isVideoStale(shot, doc);
  const hasDescription = shot.description.trim() !== "";
  const hasImages = shotImages(doc, shot).length > 0;
  const hdr = hdrClip(doc, shot);
  const finished = finishedClip(doc, shot);
  const inShot = new Set(shotIngredients(doc, shot).map((ingredient) => ingredient.id));
  const imageCount = shotImages(doc, shot).length;
  const effectsPending = shot.effects.length > 0 && video.kind === "done" && !stale && final == null;

  return (
    <div className={styles.shotCard} data-approved={shot.approved || undefined}>
      <div className={styles.shotHeader}>
        <Text as="span" variant="body" size="md" className={styles.shotTitle}>
          Shot {index + 1}
          {shot.approved ? <span className={styles.approvedBadge}>Approved</span> : null}
        </Text>
        <div className={styles.shotHeaderActions}>
          <Button
            appearance="neutral"
            hierarchy="plain"
            size="sm"
            isIconOnly
            leftIcon={<ArrowUp size={16} />}
            aria-label="Move shot up"
            disabled={index === 0}
            onClick={() => onMove(-1)}
          />
          <Button
            appearance="neutral"
            hierarchy="plain"
            size="sm"
            isIconOnly
            leftIcon={<ArrowDown size={16} />}
            aria-label="Move shot down"
            disabled={index === count - 1}
            onClick={() => onMove(1)}
          />
          <Button
            appearance="neutral"
            hierarchy="plain"
            size="sm"
            isIconOnly
            leftIcon={<Copy size={16} />}
            aria-label="Duplicate shot"
            onClick={onDuplicate}
          />
          <Button
            appearance="neutral"
            hierarchy="plain"
            size="sm"
            isIconOnly
            leftIcon={<Trash2 size={16} />}
            aria-label="Delete shot"
            onClick={onRemove}
          />
        </div>
      </div>

      <textarea
        className={`${formStyles.textarea} ${styles.shotTextarea}`}
        value={shot.description}
        placeholder="What happens in this shot? e.g. She opens the apartment door and smiles."
        onChange={(event) => onEdit({ description: event.target.value })}
      />
      {doc.ingredients.length > 0 ? (
        <div className={styles.ingredientChips}>
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            In this shot:
          </Text>
          {doc.ingredients.map((ingredient, ingredientIndex) => (
            <label key={ingredient.id} className={styles.checkboxRow}>
              <input
                type="checkbox"
                checked={inShot.has(ingredient.id)}
                onChange={() => onToggleIngredient(ingredient.id)}
              />
              <Text as="span" variant="body" size="sm">
                {ingredient.name.trim() || `Ingredient ${ingredientIndex + 1}`}
              </Text>
            </label>
          ))}
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            ({imageCount} photo{imageCount === 1 ? "" : "s"})
          </Text>
        </div>
      ) : null}
      <label className={styles.inlineSetting}>
        <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
          Clip length
        </Text>
        <select
          className={styles.select}
          value={shot.duration}
          onChange={(event) =>
            onEdit({ duration: Number(event.target.value) as StoryboardShotDuration })
          }
        >
          {STORYBOARD_SHOT_DURATIONS.map((seconds) => (
            <option key={seconds} value={seconds}>
              {seconds} s
            </option>
          ))}
        </select>
      </label>

      <div className={styles.shotMedia}>
        <div className={styles.mediaSlot}>
          {stillUrl ? (
            <button
              type="button"
              className={styles.mediaButton}
              aria-label={`Show the image of shot ${index + 1} large`}
              title="Show large"
              onClick={() => openPreview(stillOutput)}
            >
              <img src={stillUrl} alt={`Shot ${index + 1}`} className={styles.mediaFill} />
            </button>
          ) : (
            <Text as="span" variant="body" size="sm" className={styles.mediaPlaceholder}>
              {still.kind === "running"
                ? still.label
                : still.kind === "failed"
                  ? still.message
                  : "No image yet"}
            </Text>
          )}
        </div>
        <div className={styles.mediaSlot}>
          {videoUrl ? (
            <>
              <VideoPlayer src={videoUrl} label={`Shot ${index + 1} clip`} />
              <button
                type="button"
                className={styles.enlargeButton}
                aria-label={`Show the clip of shot ${index + 1} large`}
                title="Show large"
                onClick={() => openPreview(videoOutput)}
              >
                <Maximize2 size={14} />
              </button>
            </>
          ) : (
            <Text as="span" variant="body" size="sm" className={styles.mediaPlaceholder}>
              {video.kind === "running"
                ? video.label
                : video.kind === "failed"
                  ? video.message
                  : stale
                    ? "An image changed: make the clip again."
                    : effectsPending
                      ? "Applying effects…"
                      : "No clip yet"}
            </Text>
          )}
        </div>
      </div>
      {previewIndex !== null && previewItems.length > 0 ? (
        <AssetsLightbox
          items={previewItems}
          activeAssetId={previewItems[Math.min(previewIndex, previewItems.length - 1)].id}
          activeIndex={Math.min(previewIndex, previewItems.length - 1)}
          onActiveIndexChange={setPreviewIndex}
          onClose={() => setPreviewIndex(null)}
        />
      ) : null}

      <ShotOptions
        doc={doc}
        shot={shot}
        catalogs={catalogs}
        effectGenerations={shot.effects.map((step) =>
          step.job ? generationById.get(step.job.generationId) : undefined,
        )}
        onEdit={onEdit}
        onOwnStill={onOwnStill}
        onSetEffects={onSetEffects}
        onEditEffect={onEditEffect}
        onRetryEffectsFrom={onRetryEffectsFrom}
      />

      <div className={styles.shotActions}>
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="sm"
          label={shot.still ? "New image" : "Make image"}
          disabled={!canGenerateStill || !hasImages || !hasDescription || stillRunning || busy}
          onClick={onGenerateStill}
        />
        <Button
          appearance={shot.approved ? "brand" : "neutral"}
          hierarchy={shot.approved ? "primary" : "secondary"}
          size="sm"
          label={shot.approved ? "Approved" : "Approve"}
          aria-pressed={shot.approved}
          disabled={shot.still?.assetId == null || stillRunning}
          onClick={onToggleApproved}
        />
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="sm"
          label={shot.video && !stale ? "New clip" : "Make clip"}
          disabled={!shot.approved || shot.still?.assetId == null || videoRunning || busy}
          onClick={onGenerateVideo}
        />
        {canMakeHdr || hdrRunning || hdr ? (
          <Button
            appearance="neutral"
            hierarchy="secondary"
            size="sm"
            label={hdrRunning ? "Making HDR…" : hdr ? "HDR ready" : "Make HDR"}
            isLoading={hdrRunning}
            disabled={hdr != null || hdrRunning || !canMakeHdr || final == null}
            onClick={onMakeHdr}
          />
        ) : null}
        {canFinish || finishRunning || finished ? (
          <Button
            appearance="neutral"
            hierarchy="secondary"
            size="sm"
            label={finishRunning ? "Finishing…" : finished ? "Finished" : "Finish"}
            isLoading={finishRunning}
            disabled={finished != null || finishRunning || !canFinish || final == null}
            onClick={onFinish}
          />
        ) : null}
      </div>
    </div>
  );
}
