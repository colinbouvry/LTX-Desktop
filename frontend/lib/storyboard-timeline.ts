import type { Asset, Project } from '../types/project-model'
import { createTimeline, insertAssetsToTimeline } from '../views/editor/editor-actions'
import { getEditorModel, updatedProject } from '../views/editor/editor-project-bridging'
import { selectActiveTimeline } from '../views/editor/editor-selectors'
import { createInitialEditorState } from '../views/editor/editor-state'

/**
 * The project with the storyboard clips added to its assets and laid end to end, in the given
 * order, on a timeline. An empty active timeline (a new project's) takes them; otherwise a new
 * timeline does, so an earlier cut is never overwritten.
 */
export function appendStoryboardTimeline(project: Project, assets: Asset[], timelineName: string): Project {
  let state = createInitialEditorState(getEditorModel(project))
  state = {
    ...state,
    editorModel: { ...state.editorModel, assets: [...assets, ...state.editorModel.assets] },
  }
  if ((selectActiveTimeline(state)?.clips.length ?? 0) > 0) {
    state = createTimeline(state, timelineName)
  }
  state = insertAssetsToTimeline(state, { assets, trackIndex: 0, startTime: 0 })
  return updatedProject(project, state.editorModel)
}
