import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { ArrowDown, ArrowUp, RotateCcw, X } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";

import type { Generation } from "../../lib/resultsFeedModel";
import { isInFlightGeneration } from "../../lib/resultsFeedModel";
import formStyles from "../Feature/FeatureFormView.module.scss";
import { AudioAssetField } from "../Feature/fields/AudioAssetField";
import { ImageAssetField } from "../Feature/fields/ImageAssetField";
import { ImageAssetsField } from "../Feature/fields/ImageAssetsField";
import type { StoryboardCatalogs, StoryboardLoraOption } from "./storyboardCatalogs";
import {
  STORYBOARD_CAMERA_MOTIONS,
  STORYBOARD_CLIP_MODELS,
  STORYBOARD_CLIP_MODEL_LABELS,
  STORYBOARD_FPS,
  STORYBOARD_MAX_CLIP_LORAS,
  STORYBOARD_MAX_IMAGE_LORAS,
  STORYBOARD_MAX_IMAGES,
  STORYBOARD_RESOLUTIONS,
  STORYBOARD_RESOLUTION_LABELS,
  EXTEND_SECONDS,
  RETAKE_SECONDS,
  CAMERA_AZIMUTHS,
  CAMERA_DISTANCES,
  CAMERA_ELEVATIONS,
  OUTPAINT_SHARES,
  isEditEffect,
  isEffectDone,
  isEffectStarted,
  shotIngredients,
  type StoryboardCameraMotion,
  type StoryboardClipModel,
  type StoryboardDoc,
  type StoryboardEffectId,
  type StoryboardEffectStep,
  type StoryboardFps,
  type StoryboardResolution,
  type StoryboardShot,
  type StoryboardShotLora,
  type StoryboardShotPatch,
} from "./storyboardModel";
import styles from "./Storyboard.module.scss";

const CAMERA_LABELS: Record<StoryboardCameraMotion, string> = {
  none: "Free",
  static: "Locked off",
  dolly_in: "Dolly in",
  dolly_out: "Dolly out",
  dolly_left: "Dolly left",
  dolly_right: "Dolly right",
  jib_up: "Jib up",
  jib_down: "Jib down",
  focus_shift: "Focus shift",
};

/** The longest voice a clip takes. */
const VOICE_MAX_SECONDS = 20;

function Group({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className={styles.optionGroup}>
      <Text as="span" variant="body" size="sm" className={styles.optionGroupTitle}>
        {title}
      </Text>
      {children}
    </div>
  );
}

function Labeled({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className={styles.inlineSetting}>
      <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
        {label}
      </Text>
      {children}
    </label>
  );
}

function SeedInput({ value, onChange }: { value: number | null; onChange: (seed: number | null) => void }) {
  return (
    <input
      className={styles.numberInput}
      type="number"
      min={0}
      step={1}
      placeholder="Random"
      value={value ?? ""}
      onChange={(event) => {
        const raw = event.target.value.trim();
        const seed = Number.parseInt(raw, 10);
        onChange(raw === "" || Number.isNaN(seed) ? null : Math.max(0, seed));
      }}
    />
  );
}

function Checkbox({
  label,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  checked: boolean;
  disabled?: boolean;
  onChange: (checked: boolean) => void;
}) {
  return (
    <label className={styles.checkboxRow}>
      <input
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(event) => onChange(event.target.checked)}
      />
      <Text as="span" variant="body" size="sm">
        {label}
      </Text>
    </label>
  );
}

function loraStatus(option: StoryboardLoraOption | undefined, catalogs: StoryboardCatalogs): string | null {
  if (!option) return "No longer available";
  if (option.downloaded) return null;
  if (option.source === "custom") return "Weights missing: add them again in Custom LoRA";
  const progress = catalogs.downloadProgress("catalog", option.id);
  return progress != null ? `Downloading ${Math.round(progress)}%` : "Not downloaded";
}

function LoraRows({
  shot,
  catalogs,
  onChange,
}: {
  shot: StoryboardShot;
  catalogs: StoryboardCatalogs;
  onChange: (loras: StoryboardShotLora[]) => void;
}) {
  const byKey = new Map(catalogs.loras.map((option) => [`${option.source}:${option.id}`, option]));
  const chosen = new Set(shot.loras.map((lora) => `${lora.source}:${lora.id}`));
  const available = catalogs.loras.filter((option) => !chosen.has(`${option.source}:${option.id}`));
  const imageCount = shot.loras.filter((lora) => lora.onImage).length;
  const groups = ["Styles", "Camera and motion", "My LoRAs"] as const;

  function add(key: string) {
    const option = byKey.get(key);
    if (!option) return;
    const onImage = option.onImageByDefault && imageCount < STORYBOARD_MAX_IMAGE_LORAS;
    onChange([
      ...shot.loras,
      {
        source: option.source,
        id: option.id,
        name: option.name,
        scale: option.defaultScale,
        onImage,
        trigger: option.trigger,
      },
    ]);
    if (!option.downloaded) catalogs.downloadLora(option);
  }

  function patch(index: number, change: Partial<StoryboardShotLora>) {
    onChange(shot.loras.map((lora, loraIndex) => (loraIndex === index ? { ...lora, ...change } : lora)));
  }

  return (
    <>
      {shot.loras.map((lora, index) => {
        const option = byKey.get(`${lora.source}:${lora.id}`);
        const status = loraStatus(option, catalogs);
        return (
          <div key={`${lora.source}:${lora.id}`} className={styles.loraRow}>
            <div className={styles.loraHeader}>
              <Text as="span" variant="body" size="sm" className={styles.loraName}>
                {lora.name}
              </Text>
              <Button
                appearance="neutral"
                hierarchy="plain"
                size="sm"
                isIconOnly
                leftIcon={<X size={14} />}
                aria-label={`Remove ${lora.name}`}
                onClick={() => onChange(shot.loras.filter((_, loraIndex) => loraIndex !== index))}
              />
            </div>
            <div className={styles.loraControls}>
              <input
                className={styles.rangeInput}
                type="range"
                min={0}
                max={2}
                step={0.05}
                value={lora.scale}
                aria-label={`${lora.name} strength`}
                onChange={(event) => patch(index, { scale: Number(event.target.value) })}
              />
              <Text as="span" variant="body" size="sm" className={styles.hint}>
                {lora.scale.toFixed(2)}
              </Text>
              <Checkbox
                label="Image too"
                checked={lora.onImage}
                disabled={!lora.onImage && imageCount >= STORYBOARD_MAX_IMAGE_LORAS}
                onChange={(onImage) => patch(index, { onImage })}
              />
            </div>
            {status ? (
              <div className={styles.loraControls}>
                <Text as="span" variant="body" size="sm" className={styles.hint}>
                  {status}
                </Text>
                {option && !option.downloaded && option.source === "catalog" && status === "Not downloaded" ? (
                  <Button
                    appearance="neutral"
                    hierarchy="secondary"
                    size="sm"
                    label="Download"
                    onClick={() => catalogs.downloadLora(option)}
                  />
                ) : null}
              </div>
            ) : null}
          </div>
        );
      })}
      {shot.loras.length < STORYBOARD_MAX_CLIP_LORAS ? (
        <select
          className={styles.select}
          value=""
          aria-label="Add a LoRA"
          onChange={(event) => add(event.target.value)}
        >
          <option value="">+ Add a LoRA…</option>
          {groups.map((group) => {
            const options = available.filter((option) => option.group === group);
            return options.length === 0 ? null : (
              <optgroup key={group} label={group}>
                {options.map((option) => (
                  <option key={`${option.source}:${option.id}`} value={`${option.source}:${option.id}`}>
                    {option.name}
                    {option.downloaded ? "" : " (download)"}
                  </option>
                ))}
              </optgroup>
            );
          })}
        </select>
      ) : null}
      <Text as="p" variant="body" size="sm" className={styles.hint}>
        Every LoRA shapes the clip. Ticked “Image too”, it also shapes the shot's image (at most{" "}
        {STORYBOARD_MAX_IMAGE_LORAS}). On the image, the character's photos pull toward their own
        look: a style shows lightly around 1, and far above it the image can come out as the photo
        sheet itself.
      </Text>
    </>
  );
}

function effectStatus(
  doc: StoryboardDoc,
  shot: StoryboardShot,
  index: number,
  generation: Generation | undefined,
): { label: string; failed: boolean } {
  if (isEffectDone(doc, shot, index)) return { label: "Done", failed: false };
  if (isEffectStarted(doc, shot, index)) {
    if (generation && !isInFlightGeneration(generation) && generation.status !== "succeeded") {
      return { label: generation.status === "cancelled" ? "Cancelled" : "Failed", failed: true };
    }
    return { label: generation?.status === "queued" ? "Waiting in queue…" : "Running…", failed: false };
  }
  return { label: "Runs after the clip", failed: false };
}

/** What each effect's text box asks for; effects that need no words have none. */
const EFFECT_TEXT_PLACEHOLDER: Partial<Record<StoryboardEffectId, string>> = {
  "extend-end": "What happens next (empty: the shot's action goes on)",
  "extend-start": "What happens before (empty: the shot's action)",
  retake: "What happens instead in that part",
  "water-simulation": "The water, e.g. heavy rain on the street, a river in the valley",
  outpaint: "What fills the new room (optional), e.g. more of the street",
  "clean-plate": "Extra words (optional)",
  "day-to-night": "Extra words (optional), e.g. a full moon",
  colorization: "The colors (optional), e.g. a red coat and a blue car",
};

/**
 * The words and timing of one step. Words are saved when the box is left, so the step does not
 * start again at every key.
 */
function EffectSettings({
  step,
  onEdit,
}: {
  step: StoryboardEffectStep;
  onEdit: (patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>) => void;
}) {
  const [text, setText] = useState(step.text);
  const [start, setStart] = useState(String(step.start));
  useEffect(() => setText(step.text), [step.text]);
  useEffect(() => setStart(String(step.start)), [step.start]);
  const placeholder = EFFECT_TEXT_PLACEHOLDER[step.effectId];
  const range = step.effectId === "retake" ? RETAKE_SECONDS : EXTEND_SECONDS;
  const secondOptions = Array.from({ length: range.max - range.min + 1 }, (_, index) => range.min + index);
  if (step.effectId === "camera-angle") return <CameraAngleSettings step={step} onEdit={onEdit} />;
  if (placeholder == null && !isEditEffect(step.effectId)) return null;
  return (
    <div className={styles.loraControls}>
      {placeholder != null ? (
        <input
          className={styles.nameInput}
          value={text}
          placeholder={placeholder}
          aria-label="Effect text"
          onChange={(event) => setText(event.target.value)}
          onBlur={() => {
            if (text !== step.text) onEdit({ text });
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter") event.currentTarget.blur();
          }}
        />
      ) : null}
      {step.effectId === "outpaint" ? <OutpaintRoom step={step} onEdit={onEdit} /> : null}
      {step.effectId === "retake" ? (
        <label className={styles.inlineSetting}>
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            From second
          </Text>
          <input
            className={styles.numberInput}
            type="number"
            min={0}
            step={0.5}
            value={start}
            aria-label="Retake start"
            onChange={(event) => setStart(event.target.value)}
            onBlur={() => {
              const seconds = Number(start);
              if (Number.isFinite(seconds) && seconds >= 0 && seconds !== step.start) onEdit({ start: seconds });
              else setStart(String(step.start));
            }}
          />
        </label>
      ) : null}
      {isEditEffect(step.effectId) ? (
        <label className={styles.inlineSetting}>
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            {step.effectId === "retake" ? "Length" : "Seconds added"}
          </Text>
          <select
            className={styles.select}
            value={Math.min(range.max, Math.max(range.min, Math.round(step.seconds)))}
            aria-label={step.effectId === "retake" ? "Retake length" : "Seconds added"}
            onChange={(event) => onEdit({ seconds: Number(event.target.value) })}
          >
            {secondOptions.map((seconds) => (
              <option key={seconds} value={seconds}>
                {seconds} s
              </option>
            ))}
          </select>
        </label>
      ) : null}
    </div>
  );
}

type EffectStepPatch = Partial<
  Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">
>;

const CAMERA_ANGLE_FIELDS = [
  { key: "azimuth", label: "Side", options: CAMERA_AZIMUTHS },
  { key: "elevation", label: "Height", options: CAMERA_ELEVATIONS },
  { key: "distance", label: "Distance", options: CAMERA_DISTANCES },
] as const;

/** Where the second camera stands, in the words the adapter knows. Small moves work best. */
function CameraAngleSettings({
  step,
  onEdit,
}: {
  step: StoryboardEffectStep;
  onEdit: (patch: EffectStepPatch) => void;
}) {
  return (
    <div className={styles.loraControls}>
      {CAMERA_ANGLE_FIELDS.map(({ key, label, options }) => (
        <label key={key} className={styles.inlineSetting}>
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            {label}
          </Text>
          <select
            className={styles.select}
            value={step.angle[key]}
            aria-label={`Camera ${label.toLowerCase()}`}
            onChange={(event) => onEdit({ angle: { ...step.angle, [key]: event.target.value } })}
          >
            {options.map((option) => (
              <option key={option} value={option}>
                {option}
              </option>
            ))}
          </select>
        </label>
      ))}
      <Text as="span" variant="body" size="sm" className={styles.hint}>
        Small moves work best. For a bigger one, add the effect twice.
      </Text>
    </div>
  );
}

const ROOM_SIDES = [
  { key: "left", label: "Left" },
  { key: "right", label: "Right" },
  { key: "top", label: "Top" },
  { key: "bottom", label: "Bottom" },
] as const;

/** How much room each side of the frame gets, as a share of the frame. */
function OutpaintRoom({
  step,
  onEdit,
}: {
  step: StoryboardEffectStep;
  onEdit: (patch: EffectStepPatch) => void;
}) {
  return (
    <>
      {ROOM_SIDES.map(({ key, label }) => (
        <label key={key} className={styles.inlineSetting}>
          <Text as="span" variant="body" size="sm" className={styles.hint}>
            {label}
          </Text>
          <select
            className={styles.select}
            value={step.room[key]}
            aria-label={`Room on the ${label.toLowerCase()}`}
            onChange={(event) => onEdit({ room: { ...step.room, [key]: Number(event.target.value) } })}
          >
            {OUTPAINT_SHARES.map((share) => (
              <option key={share} value={share}>
                {share === 0 ? "none" : `+${Math.round(share * 100)}%`}
              </option>
            ))}
          </select>
        </label>
      ))}
    </>
  );
}

function EffectRows({
  doc,
  shot,
  catalogs,
  effectGenerations,
  onSetEffects,
  onEditEffect,
  onRetryFrom,
}: {
  doc: StoryboardDoc;
  shot: StoryboardShot;
  catalogs: StoryboardCatalogs;
  effectGenerations: (Generation | undefined)[];
  onSetEffects: (effectIds: StoryboardEffectId[]) => void;
  onEditEffect: (index: number, patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>) => void;
  onRetryFrom: (index: number) => void;
}) {
  const ids = shot.effects.map((step) => step.effectId);
  const byId = new Map(catalogs.effects.map((option) => [option.id, option]));
  const move = (index: number, offset: -1 | 1) => {
    const next = [...ids];
    [next[index], next[index + offset]] = [next[index + offset], next[index]];
    onSetEffects(next);
  };
  return (
    <>
      {shot.effects.map((step, index) => {
        const option = byId.get(step.effectId);
        const status = effectStatus(doc, shot, index, effectGenerations[index]);
        const progress = option ? catalogs.downloadProgress("effect", option.id, option.variantId) : null;
        return (
          <div key={`${step.effectId}-${index}`} className={styles.loraRow}>
            <div className={styles.loraHeader}>
              <Text as="span" variant="body" size="sm" className={styles.loraName}>
                {index + 1}. {option?.name ?? step.effectId}
              </Text>
              <div className={styles.shotHeaderActions}>
                <Button
                  appearance="neutral"
                  hierarchy="plain"
                  size="sm"
                  isIconOnly
                  leftIcon={<ArrowUp size={14} />}
                  aria-label="Run earlier"
                  disabled={index === 0}
                  onClick={() => move(index, -1)}
                />
                <Button
                  appearance="neutral"
                  hierarchy="plain"
                  size="sm"
                  isIconOnly
                  leftIcon={<ArrowDown size={14} />}
                  aria-label="Run later"
                  disabled={index === shot.effects.length - 1}
                  onClick={() => move(index, 1)}
                />
                <Button
                  appearance="neutral"
                  hierarchy="plain"
                  size="sm"
                  isIconOnly
                  leftIcon={<X size={14} />}
                  aria-label="Remove effect"
                  onClick={() => onSetEffects(ids.filter((_, effectIndex) => effectIndex !== index))}
                />
              </div>
            </div>
            <div className={styles.loraControls}>
              <Text
                as="span"
                variant="body"
                size="sm"
                className={status.failed ? formStyles.fieldError : styles.hint}
              >
                {option && !option.downloaded
                  ? progress != null
                    ? `Downloading ${Math.round(progress)}%`
                    : "Not downloaded"
                  : status.label}
              </Text>
              {option && !option.downloaded && progress == null ? (
                <Button
                  appearance="neutral"
                  hierarchy="secondary"
                  size="sm"
                  label="Download"
                  onClick={() => catalogs.downloadEffect(option)}
                />
              ) : null}
              {status.failed ? (
                <Button
                  appearance="neutral"
                  hierarchy="secondary"
                  size="sm"
                  leftIcon={<RotateCcw size={14} />}
                  label="Try again"
                  onClick={() => onRetryFrom(index)}
                />
              ) : null}
            </div>
            <EffectSettings step={step} onEdit={(patch) => onEditEffect(index, patch)} />
          </div>
        );
      })}
      <select
        className={styles.select}
        value=""
        aria-label="Add an effect"
        onChange={(event) => {
          const option = byId.get(event.target.value as StoryboardEffectId);
          if (!option) return;
          onSetEffects([...ids, option.id]);
          if (!option.downloaded) catalogs.downloadEffect(option);
        }}
      >
        <option value="">+ Add an effect…</option>
        {catalogs.effects.map((option) => (
          <option key={option.id} value={option.id}>
            {option.name}
            {option.downloaded ? "" : " (download)"}
          </option>
        ))}
      </select>
      <Text as="p" variant="body" size="sm" className={styles.hint}>
        Effects run one after the other on the finished clip. The timeline gets the last one. Put
        Extend and Retake before Upscale to 4K: they work up to 1080p.
      </Text>
    </>
  );
}

/** Every setting of one shot, folded away until the user opens it. */
export function ShotOptions({
  doc,
  shot,
  catalogs,
  effectGenerations,
  onEdit,
  onOwnStill,
  onSetEffects,
  onEditEffect,
  onRetryEffectsFrom,
}: {
  doc: StoryboardDoc;
  shot: StoryboardShot;
  catalogs: StoryboardCatalogs;
  effectGenerations: (Generation | undefined)[];
  onEdit: (patch: StoryboardShotPatch) => void;
  onOwnStill: (assetId: string) => void;
  onSetEffects: (effectIds: StoryboardEffectId[]) => void;
  onEditEffect: (index: number, patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>) => void;
  onRetryEffectsFrom: (index: number) => void;
}) {
  const commonCount = shotIngredients(doc, shot).reduce(
    (count, ingredient) => count + ingredient.images.length,
    0,
  );
  const ownStill = shot.still != null && shot.still.generationId == null ? shot.still.assetId : null;
  const isLast = doc.shots[doc.shots.length - 1]?.id === shot.id;
  const summary = [
    shot.loras.length > 0 ? `${shot.loras.length} LoRA${shot.loras.length > 1 ? "s" : ""}` : null,
    shot.effects.length > 0 ? `${shot.effects.length} effect${shot.effects.length > 1 ? "s" : ""}` : null,
    shot.voice ? "voice" : null,
  ]
    .filter(Boolean)
    .join(" · ");

  return (
    <details className={styles.options}>
      <summary className={styles.optionsSummary}>
        <Text as="span" variant="body" size="sm">
          Options{summary ? ` (${summary})` : ""}
        </Text>
      </summary>
      <div className={styles.optionsBody}>
        <Group title="Extra ingredients for this shot only">
          <ImageAssetsField
            field={{
              id: `shot-${shot.id}-images`,
              label: "Photos",
              hint: "A prop, a place, someone who only appears here…",
            }}
            value={shot.images}
            maxCount={Math.max(0, STORYBOARD_MAX_IMAGES - commonCount)}
            onChange={(images) => onEdit({ images: images.map(({ assetId }) => ({ assetId })) })}
          />
        </Group>

        <Group title="LoRAs">
          <LoraRows shot={shot} catalogs={catalogs} onChange={(loras) => onEdit({ loras })} />
        </Group>

        <Group title="Image">
          <label className={formStyles.field}>
            <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
              Extra details for the image only
            </Text>
            <textarea
              className={`${formStyles.textarea} ${styles.shotTextarea}`}
              value={shot.imageDetails}
              placeholder="e.g. Close-up, she looks at the camera, three-quarter view."
              onChange={(event) => onEdit({ imageDetails: event.target.value })}
            />
          </label>
          <div className={styles.settingsRow}>
            <Labeled label={`Likeness ${shot.imageStrength.toFixed(2)}`}>
              <input
                className={styles.rangeInput}
                type="range"
                min={0.5}
                max={2}
                step={0.05}
                value={shot.imageStrength}
                onChange={(event) => onEdit({ imageStrength: Number(event.target.value) })}
              />
            </Labeled>
            <Labeled label="Seed">
              <SeedInput value={shot.imageSeed} onChange={(imageSeed) => onEdit({ imageSeed })} />
            </Labeled>
          </div>
          <Checkbox
            label="Show the face (untick for a shot from behind)"
            checked={shot.showFace}
            onChange={(showFace) => onEdit({ showFace })}
          />
          <ImageAssetField
            field={{ id: `shot-${shot.id}-own-still`, label: "Or use my own image" }}
            value={ownStill ? { assetId: ownStill } : null}
            onChange={(value) => {
              if (value) onOwnStill(value.assetId);
            }}
          />
        </Group>

        <Group title="Clip">
          <label className={formStyles.field}>
            <Text as="span" variant="body" size="sm" className={formStyles.fieldLabel}>
              What moves (leave empty to use the shot description)
            </Text>
            <textarea
              className={`${formStyles.textarea} ${styles.shotTextarea}`}
              value={shot.motion}
              placeholder="e.g. She turns her head slowly and smiles, the camera pushes in."
              onChange={(event) => onEdit({ motion: event.target.value })}
            />
          </label>
          <div className={styles.settingsRow}>
            <Labeled label="Model">
              <select
                className={styles.select}
                value={shot.clipModel}
                onChange={(event) => onEdit({ clipModel: event.target.value as StoryboardClipModel })}
              >
                {STORYBOARD_CLIP_MODELS.map((model) => (
                  <option key={model} value={model}>
                    {STORYBOARD_CLIP_MODEL_LABELS[model]}
                  </option>
                ))}
              </select>
            </Labeled>
            <Labeled label="Camera">
              <select
                className={styles.select}
                value={shot.cameraMotion}
                onChange={(event) =>
                  onEdit({ cameraMotion: event.target.value as StoryboardCameraMotion })
                }
              >
                {STORYBOARD_CAMERA_MOTIONS.map((motion) => (
                  <option key={motion} value={motion}>
                    {CAMERA_LABELS[motion]}
                  </option>
                ))}
              </select>
            </Labeled>
            <Labeled label="FPS">
              <select
                className={styles.select}
                value={shot.fps}
                onChange={(event) => onEdit({ fps: Number(event.target.value) as StoryboardFps })}
              >
                {STORYBOARD_FPS.map((fps) => (
                  <option key={fps} value={fps}>
                    {fps}
                  </option>
                ))}
              </select>
            </Labeled>
            <Labeled label="Resolution">
              <select
                className={styles.select}
                value={shot.resolution ?? ""}
                onChange={(event) =>
                  onEdit({
                    resolution: event.target.value === "" ? null : (event.target.value as StoryboardResolution),
                  })
                }
              >
                <option value="">Storyboard ({doc.resolution})</option>
                {STORYBOARD_RESOLUTIONS.map((resolution) => (
                  <option key={resolution} value={resolution}>
                    {STORYBOARD_RESOLUTION_LABELS[resolution]}
                  </option>
                ))}
              </select>
            </Labeled>
            <Labeled label="Seed">
              <SeedInput value={shot.clipSeed} onChange={(clipSeed) => onEdit({ clipSeed })} />
            </Labeled>
          </div>
          <Checkbox
            label="Clip from the ingredients (keeps their look when the camera moves or a face turns)"
            checked={shot.clipFromIngredients}
            disabled={shot.voice != null || commonCount + shot.images.length === 0}
            onChange={(clipFromIngredients) => onEdit({ clipFromIngredients })}
          />
          {shot.clipFromIngredients && shot.voice == null ? (
            <Text as="p" variant="body" size="sm" className={styles.hint}>
              The photos and the image guide every frame, but the model frames the shot itself: the
              clip may not start on the image. Write the camera move in "What moves"; the Model and
              Camera settings are not used.
            </Text>
          ) : null}
          <Checkbox
            label="End on the next shot's image (seamless cut)"
            checked={shot.endOnNextShot}
            disabled={isLast || shot.voice != null || shot.clipFromIngredients}
            onChange={(endOnNextShot) => onEdit({ endOnNextShot })}
          />
          <AudioAssetField
            field={{ id: `shot-${shot.id}-voice`, label: "Voice (lips follow it; the clip lasts as long)" }}
            value={shot.voice}
            trimCapSeconds={VOICE_MAX_SECONDS}
            onChange={(voice) => onEdit({ voice: voice ? { assetId: voice.assetId } : null })}
          />
          {shot.voice && shot.loras.length > 0 ? (
            <Text as="p" variant="body" size="sm" className={styles.hint}>
              A clip with a voice takes no LoRA: the LoRAs only shape the image.
            </Text>
          ) : null}
        </Group>

        <Group title="Avoid">
          <textarea
            className={`${formStyles.textarea} ${styles.shotTextarea}`}
            value={shot.negativePrompt}
            placeholder="What you don't want, for the image and the clip."
            aria-label="Negative prompt"
            onChange={(event) => onEdit({ negativePrompt: event.target.value })}
          />
        </Group>

        <Group title="Effects after the clip">
          <EffectRows
            doc={doc}
            shot={shot}
            catalogs={catalogs}
            effectGenerations={effectGenerations}
            onSetEffects={onSetEffects}
            onEditEffect={onEditEffect}
            onRetryFrom={onRetryEffectsFrom}
          />
        </Group>
      </div>
    </details>
  );
}
