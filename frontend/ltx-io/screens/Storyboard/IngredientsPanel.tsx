import { Button } from "@ds/Button/Button";
import { Text } from "@ds/Text/Text";
import { Trash2 } from "lucide-react";

import formStyles from "../Feature/FeatureFormView.module.scss";
import { ImageAssetsField } from "../Feature/fields/ImageAssetsField";
import { STORYBOARD_MAX_IMAGES, type StoryboardIngredient } from "./storyboardModel";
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
}: {
  ingredients: StoryboardIngredient[];
  onAdd: () => void;
  onEdit: (ingredientId: string, patch: Partial<Omit<StoryboardIngredient, "id">>) => void;
  onRemove: (ingredientId: string) => void;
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
