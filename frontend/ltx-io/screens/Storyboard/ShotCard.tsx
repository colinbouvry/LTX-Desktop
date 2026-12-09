import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { ArrowDown, ArrowUp, Trash2 } from "lucide-react";

import { VideoPlayer } from "../../components/VideoView/VideoPlayer";
import { staticFailureNotice } from "../../lib/staticFailureNotices";
import type { Generation } from "../../lib/resultsFeedModel";
import { isInFlightGeneration } from "../../lib/resultsFeedModel";
import { useExploreRuntime } from "../../runtime/ExploreRuntime";
import formStyles from "../Feature/FeatureFormView.module.scss";
import {
  STORYBOARD_SHOT_DURATIONS,
  isVideoStale,
  type StoryboardShot,
  type StoryboardShotDuration,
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
  index,
  count,
  shot,
  stillGeneration,
  videoGeneration,
  canGenerateStill,
  busy,
  onEdit,
  onMove,
  onRemove,
  onGenerateStill,
  onToggleApproved,
  onGenerateVideo,
}: {
  index: number;
  count: number;
  shot: StoryboardShot;
  stillGeneration: Generation | undefined;
  videoGeneration: Generation | undefined;
  canGenerateStill: boolean;
  busy: boolean;
  onEdit: (patch: Partial<Pick<StoryboardShot, "description" | "duration">>) => void;
  onMove: (offset: -1 | 1) => void;
  onRemove: () => void;
  onGenerateStill: () => void;
  onToggleApproved: () => void;
  onGenerateVideo: () => void;
}) {
  const runtime = useExploreRuntime();
  const stillOutput = stillGeneration?.status === "succeeded" ? stillGeneration.outputs[0] : undefined;
  const videoOutput = videoGeneration?.status === "succeeded" ? videoGeneration.outputs[0] : undefined;
  const still = jobView(stillGeneration, shot.still != null, "Making the image…");
  const video = jobView(videoGeneration, shot.video != null, "Making the clip…");
  const stillUrl = stillOutput ? runtime.mediaUrlForAsset(stillOutput) : null;
  const videoUrl = videoOutput ? runtime.mediaUrlForAsset(videoOutput) : null;
  const stillRunning = still.kind === "running";
  const videoRunning = video.kind === "running";
  const stale = isVideoStale(shot);
  const hasDescription = shot.description.trim() !== "";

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
            <img src={stillUrl} alt={`Shot ${index + 1}`} className={styles.mediaFill} />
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
          {videoUrl && !stale ? (
            <VideoPlayer src={videoUrl} label={`Shot ${index + 1} clip`} />
          ) : (
            <Text as="span" variant="body" size="sm" className={styles.mediaPlaceholder}>
              {video.kind === "running"
                ? video.label
                : video.kind === "failed"
                  ? video.message
                  : stale
                    ? "The image changed: make the clip again."
                    : "No clip yet"}
            </Text>
          )}
        </div>
      </div>

      <div className={styles.shotActions}>
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="sm"
          label={shot.still ? "New image" : "Make image"}
          disabled={!canGenerateStill || !hasDescription || stillRunning || busy}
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
      </div>
    </div>
  );
}
