import { create } from "zustand";

import {
  addIngredient,
  addShot,
  editIngredient,
  removeIngredient,
  setHdr,
  setFinished,
  toggleShotIngredient,
  addTurnaroundViews,
  closeTurnaround,
  startTurnaround,
  clearEffectsFrom,
  duplicateShot,
  editShot,
  emptyStoryboard,
  finishJob,
  mergeStoryboardRuns,
  moveShot,
  parseStoryboardDoc,
  removeShot,
  setEffects,
  editEffectStep,
  startEffect,
  startStill,
  startVideo,
  toggleApproved,
  setOwnStill,
  type StoryboardDoc,
  type StoryboardEffectId,
  type StoryboardEffectStep,
  type StoryboardIngredient,
  type StoryboardShotPatch,
} from "../screens/Storyboard/storyboardModel";

const STORAGE_KEY = "ltx-desktop.storyboard.v1";

function readSaved(): StoryboardDoc {
  try {
    return parseStoryboardDoc(localStorage.getItem(STORAGE_KEY));
  } catch {
    return emptyStoryboard();
  }
}

function newShotId(): string {
  return `shot-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function newIngredientId(): string {
  return `ingredient-${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

type StoryboardStore = {
  doc: StoryboardDoc;
  update: (patch: Partial<Omit<StoryboardDoc, "shots" | "version" | "ingredients">>) => void;
  addIngredient: () => void;
  editIngredient: (ingredientId: string, patch: Partial<Omit<StoryboardIngredient, "id">>) => void;
  removeIngredient: (ingredientId: string) => void;
  toggleShotIngredient: (shotId: string, ingredientId: string) => void;
  setHdr: (shotId: string, fromAssetId: string, assetId: string) => void;
  setFinished: (shotId: string, fromAssetId: string, assetId: string) => void;
  startTurnaround: (ingredientId: string, generationId: string, sourceAssetId: string, views: number) => void;
  addTurnaroundViews: (ingredientId: string, generationId: string, assetIds: string[]) => void;
  closeTurnaround: (ingredientId: string, generationId: string) => void;
  addShot: () => void;
  removeShot: (shotId: string) => void;
  moveShot: (shotId: string, offset: -1 | 1) => void;
  duplicateShot: (shotId: string) => void;
  editShot: (shotId: string, patch: StoryboardShotPatch) => void;
  startStill: (shotId: string, generationId: string) => void;
  setOwnStill: (shotId: string, assetId: string) => void;
  startVideo: (shotId: string, generationId: string) => void;
  setEffects: (shotId: string, effectIds: StoryboardEffectId[]) => void;
  editEffectStep: (
    shotId: string,
    index: number,
    patch: Partial<Pick<StoryboardEffectStep, "text" | "seconds" | "start" | "angle" | "room">>,
  ) => void;
  startEffect: (shotId: string, index: number, generationId: string, fromAssetId: string) => void;
  clearEffectsFrom: (shotId: string, index: number) => void;
  finishJob: (generationId: string, assetId: string) => void;
  toggleApproved: (shotId: string) => void;
  reset: () => void;
  replace: (doc: StoryboardDoc) => void;
  /** Brings the runs of a storyboard the MCP server sent into this one (mergeStoryboardRuns). */
  mergeRuns: (update: StoryboardDoc) => void;
};

/** The one storyboard of this device. It is saved on every change and read back at launch. */
export const useStoryboardStore = create<StoryboardStore>((set) => {
  const apply = (change: (doc: StoryboardDoc) => StoryboardDoc) =>
    set((state) => {
      const doc = change(state.doc);
      return doc === state.doc ? state : { doc };
    });
  return {
    doc: readSaved(),
    update: (patch) => apply((doc) => ({ ...doc, ...patch })),
    addIngredient: () => apply((doc) => addIngredient(doc, newIngredientId())),
    editIngredient: (ingredientId, patch) => apply((doc) => editIngredient(doc, ingredientId, patch)),
    removeIngredient: (ingredientId) => apply((doc) => removeIngredient(doc, ingredientId)),
    toggleShotIngredient: (shotId, ingredientId) =>
      apply((doc) => toggleShotIngredient(doc, shotId, ingredientId)),
    setHdr: (shotId, fromAssetId, assetId) => apply((doc) => setHdr(doc, shotId, fromAssetId, assetId)),
    setFinished: (shotId, fromAssetId, assetId) =>
      apply((doc) => setFinished(doc, shotId, fromAssetId, assetId)),
    startTurnaround: (ingredientId, generationId, sourceAssetId, views) =>
      apply((doc) => startTurnaround(doc, ingredientId, generationId, sourceAssetId, views)),
    addTurnaroundViews: (ingredientId, generationId, assetIds) =>
      apply((doc) => addTurnaroundViews(doc, ingredientId, generationId, assetIds)),
    closeTurnaround: (ingredientId, generationId) =>
      apply((doc) => closeTurnaround(doc, ingredientId, generationId)),
    addShot: () => apply((doc) => addShot(doc, newShotId())),
    removeShot: (shotId) => apply((doc) => removeShot(doc, shotId)),
    moveShot: (shotId, offset) => apply((doc) => moveShot(doc, shotId, offset)),
    duplicateShot: (shotId) => apply((doc) => duplicateShot(doc, shotId, newShotId())),
    editShot: (shotId, patch) => apply((doc) => editShot(doc, shotId, patch)),
    startStill: (shotId, generationId) => apply((doc) => startStill(doc, shotId, generationId)),
    setOwnStill: (shotId, assetId) => apply((doc) => setOwnStill(doc, shotId, assetId)),
    startVideo: (shotId, generationId) => apply((doc) => startVideo(doc, shotId, generationId)),
    setEffects: (shotId, effectIds) => apply((doc) => setEffects(doc, shotId, effectIds)),
    editEffectStep: (shotId, index, patch) => apply((doc) => editEffectStep(doc, shotId, index, patch)),
    startEffect: (shotId, index, generationId, fromAssetId) =>
      apply((doc) => startEffect(doc, shotId, index, generationId, fromAssetId)),
    clearEffectsFrom: (shotId, index) => apply((doc) => clearEffectsFrom(doc, shotId, index)),
    finishJob: (generationId, assetId) => apply((doc) => finishJob(doc, generationId, assetId)),
    toggleApproved: (shotId) => apply((doc) => toggleApproved(doc, shotId)),
    reset: () => apply(() => emptyStoryboard()),
    replace: (doc) => apply(() => doc),
    mergeRuns: (update) => apply((doc) => mergeStoryboardRuns(doc, update).doc),
  };
});

useStoryboardStore.subscribe((state, previous) => {
  if (state.doc === previous.doc) return;
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.doc));
  } catch {
    // A full or blocked storage keeps the board for this session only.
  }
});
