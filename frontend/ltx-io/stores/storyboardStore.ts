import { create } from "zustand";

import {
  addShot,
  editShot,
  emptyStoryboard,
  finishJob,
  moveShot,
  parseStoryboardDoc,
  removeShot,
  startStill,
  startVideo,
  toggleApproved,
  type StoryboardDoc,
  type StoryboardShot,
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

type StoryboardStore = {
  doc: StoryboardDoc;
  update: (patch: Partial<Omit<StoryboardDoc, "shots" | "version">>) => void;
  addShot: () => void;
  removeShot: (shotId: string) => void;
  moveShot: (shotId: string, offset: -1 | 1) => void;
  editShot: (shotId: string, patch: Partial<Pick<StoryboardShot, "description" | "duration">>) => void;
  startStill: (shotId: string, generationId: string) => void;
  startVideo: (shotId: string, generationId: string) => void;
  finishJob: (generationId: string, assetId: string) => void;
  toggleApproved: (shotId: string) => void;
  reset: () => void;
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
    addShot: () => apply((doc) => addShot(doc, newShotId())),
    removeShot: (shotId) => apply((doc) => removeShot(doc, shotId)),
    moveShot: (shotId, offset) => apply((doc) => moveShot(doc, shotId, offset)),
    editShot: (shotId, patch) => apply((doc) => editShot(doc, shotId, patch)),
    startStill: (shotId, generationId) => apply((doc) => startStill(doc, shotId, generationId)),
    startVideo: (shotId, generationId) => apply((doc) => startVideo(doc, shotId, generationId)),
    finishJob: (generationId, assetId) => apply((doc) => finishJob(doc, generationId, assetId)),
    toggleApproved: (shotId) => apply((doc) => toggleApproved(doc, shotId)),
    reset: () => apply(() => emptyStoryboard()),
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
