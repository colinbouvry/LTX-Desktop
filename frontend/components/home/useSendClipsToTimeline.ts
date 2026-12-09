import { useCallback } from "react";
import { useNavigate } from "react-router";

import { useProjects } from "../../contexts/ProjectContext";
import { addVisualAssetToProject } from "../../lib/asset-copy";
import { openProject } from "../../lib/project-navigation";
import { appendStoryboardTimeline } from "../../lib/storyboard-timeline";
import type { Asset } from "../../types/project-model";
// eslint-disable-next-line no-restricted-imports
import type { ExploreTimelineRequest } from "@/ltx-io/runtime/ExploreRuntime";

function newAssetId(): string {
  return `asset-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`;
}

/**
 * The Desktop side of `ExploreRuntime.sendClipsToTimeline`: copy each clip into the project
 * folder, lay them end to end on a timeline, then open the project in the editor.
 */
export function useSendClipsToTimeline() {
  const { getProject, createProject, setProject, activateProject, setCurrentTab } = useProjects();
  const navigate = useNavigate();
  return useCallback(
    async ({ clips, projectId, projectName, timelineName }: ExploreTimelineRequest) => {
      const project = (projectId ? getProject(projectId) : null) ?? createProject(projectName);
      const assets: Asset[] = [];
      for (const { asset, prompt } of clips) {
        if (!asset.path) throw new Error("A clip has no file on this computer.");
        const copied = await addVisualAssetToProject(asset.path, project.id, "video");
        if (!copied) throw new Error("A clip could not be copied into the project.");
        const durationMs =
          asset.metadata.mediaType === "video" ? asset.metadata.metadata.durationMs : undefined;
        const createdAt = Date.now();
        assets.push({
          id: newAssetId(),
          type: "video",
          path: copied.path,
          bigThumbnailPath: copied.bigThumbnailPath,
          smallThumbnailPath: copied.smallThumbnailPath,
          width: copied.width,
          height: copied.height,
          prompt,
          resolution: copied.height ? `${copied.height}p` : "",
          // Without it the clip lands as 5 s whatever its length.
          duration: durationMs != null ? durationMs / 1000 : undefined,
          createdAt,
          takes: [
            {
              path: copied.path,
              bigThumbnailPath: copied.bigThumbnailPath,
              smallThumbnailPath: copied.smallThumbnailPath,
              width: copied.width,
              height: copied.height,
              createdAt,
            },
          ],
          activeTakeIndex: 0,
        });
      }
      // Read again: the copies above took time, and the project may have changed meanwhile.
      const latest = getProject(project.id) ?? project;
      setProject(project.id, appendStoryboardTimeline(latest, assets, timelineName));
      openProject(project.id, { activateProject, setCurrentTab, navigate }, "video-editor");
      return project.id;
    },
    [getProject, createProject, setProject, activateProject, setCurrentTab, navigate],
  );
}
