import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { Trash2 } from "lucide-react";
import { useState } from "react";

import formStyles from "../Feature/FeatureFormView.module.scss";
import { ImageAssetsField } from "../Feature/fields/ImageAssetsField";
import {
  STORYBOARD_MAX_IMAGES,
  TURNAROUND_DEFAULT_VIEWS,
  turnaroundRoom,
  type StoryboardIngredient,
} from "./storyboardModel";
import styles from "./Storyboard.module.scss";

/**
 * The storyboard's ingredients: characters, props, places. Each has photos and a short
 * description. Every shot then picks the ones it shows.
 */
export function IngredientsPanel({
  ingredients,
  onAdd,
  onEdit,
  onRemove,
  canMakeViews,
  onMakeViews,
}: {
  ingredients: StoryboardIngredient[];
  onAdd: () => void;
  onEdit: (ingredientId: string, patch: Partial<Omit<StoryboardIngredient, "id">>) => void;
  onRemove: (ingredientId: string) => void;
  canMakeViews: boolean;
  onMakeViews: (ingredientId: string, sourceAssetId: string, views: number) => void;
}) {
  return (
    <div className={styles.optionGroup}>
      <Text as="span" variant="body" size="md" className={formStyles.fieldLabel}>
        Ingredients
      </Text>
      <Text as="p" variant="body" size="sm" className={styles.hint}>
        Characters, objects, places… Give each its photos once. In every shot, tick the ones that
        appear (at most {STORYBOARD_MAX_IMAGES} photos per shot).
      </Text>
      {ingredients.map((ingredient, index) => (
        <div key={ingredient.id} className={styles.ingredientCard}>
          <div className={styles.loraHeader}>
            <input
              className={styles.nameInput}
              value={ingredient.name}
              placeholder={`Ingredient ${index + 1}, e.g. Elise, the red car, the apartment`}
              aria-label="Ingredient name"
              onChange={(event) => onEdit(ingredient.id, { name: event.target.value })}
            />
            <Button
              appearance="neutral"
              hierarchy="plain"
              size="sm"
              isIconOnly
              leftIcon={<Trash2 size={16} />}
              aria-label={`Remove ${ingredient.name || "ingredient"}`}
              onClick={() => onRemove(ingredient.id)}
            />
          </div>
          <ImageAssetsField
            field={{ id: `ingredient-${ingredient.id}`, label: "Photos" }}
            value={ingredient.images}
            maxCount={STORYBOARD_MAX_IMAGES}
            onChange={(images) =>
              onEdit(ingredient.id, { images: images.map(({ assetId }) => ({ assetId })) })
            }
          />
          <TurnaroundRow
            ingredient={ingredient}
            canMakeViews={canMakeViews}
            onMakeViews={(sourceAssetId, views) => onMakeViews(ingredient.id, sourceAssetId, views)}
          />
          <textarea
            className={`${formStyles.textarea} ${styles.shotTextarea}`}
            value={ingredient.description}
            placeholder="Short description, e.g. a woman in her thirties with short brown hair and a green coat."
            aria-label="Ingredient description"
            onChange={(event) => onEdit(ingredient.id, { description: event.target.value })}
          />
        </div>
      ))}
      <div>
        <Button
          appearance="neutral"
          hierarchy="secondary"
          size="sm"
          label="Add ingredient"
          onClick={onAdd}
        />
      </div>
    </div>
  );
}

/**
 * More angles from one photo: a short clip turns the ingredient from the front to its profile,
 * and frames taken along it (three-quarter, profile…) join its photos.
 */
function TurnaroundRow({
  ingredient,
  canMakeViews,
  onMakeViews,
}: {
  ingredient: StoryboardIngredient;
  canMakeViews: boolean;
  onMakeViews: (sourceAssetId: string, views: number) => void;
}) {
  const [sourceAssetId, setSourceAssetId] = useState<string | null>(null);
  const [views, setViews] = useState(TURNAROUND_DEFAULT_VIEWS);
  if (ingredient.images.length === 0) return null;
  const room = turnaroundRoom(ingredient);
  const running = ingredient.turnaround != null && !ingredient.turnaround.done;
  const source =
    ingredient.images.find((image) => image.assetId === sourceAssetId)?.assetId ?? ingredient.images[0].assetId;
  const count = Math.min(views, room);
  return (
    <div className={styles.turnaroundRow}>
      <Text as="span" variant="body" size="sm" className={styles.hint}>
        Make more angles (three-quarter, profile) from
      </Text>
      <select
        className={styles.select}
        value={source}
        aria-label="Photo to turn around"
        disabled={running}
        onChange={(event) => setSourceAssetId(event.target.value)}
      >
        {ingredient.images.map((image, index) => (
          <option key={image.assetId} value={image.assetId}>
            Photo {index + 1}
          </option>
        ))}
      </select>
      <select
        className={styles.select}
        value={count}
        aria-label="Number of new views"
        disabled={running || room === 0}
        onChange={(event) => setViews(Number(event.target.value))}
      >
        {Array.from({ length: Math.max(room, 1) }, (_, index) => index + 1).map((option) => (
          <option key={option} value={option}>
            {option} view{option > 1 ? "s" : ""}
          </option>
        ))}
      </select>
      <Button
        appearance="neutral"
        hierarchy="secondary"
        size="sm"
        label={running ? "Making views…" : "Make views"}
        isLoading={running}
        disabled={running || room === 0 || !canMakeViews}
        onClick={() => onMakeViews(source, count)}
      />
      {room === 0 ? (
        <Text as="span" variant="body" size="sm" className={styles.hint}>
          This ingredient already has {STORYBOARD_MAX_IMAGES} photos.
        </Text>
      ) : null}
    </div>
  );
}
