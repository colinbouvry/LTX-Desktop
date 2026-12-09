import { Button } from "@ds/Button/Button";
import { Flex } from "@ds/layout/Flex/Flex";
import { Text } from "@ds/Text/Text";
import { useCallback } from "react";

import { useModalContext } from "../../components/shared/Modal/ModalContext";

export type StoryboardConfirmation = {
  title: string;
  description: string;
  confirmLabel: string;
};

/**
 * A plain yes/no dialog. Not the delete confirmation: its "Don't ask me again" is the delete
 * preference, which must not silence these questions.
 */
export function useConfirmStoryboardAction() {
  const { hideConfirmation, showConfirmation } = useModalContext();
  return useCallback(
    (options: StoryboardConfirmation, onConfirm: () => void) => {
      showConfirmation({
        confirmationName: "storyboard-confirmation",
        content: (
          <Flex direction="column" gap="md" style={{ maxWidth: 400 }}>
            <Flex direction="column" gap="xs">
              <Text as="h2" variant="heading" size="sm">
                {options.title}
              </Text>
              <Text as="p" variant="body" size="md">
                {options.description}
              </Text>
            </Flex>
            <Flex gap="sm" justify="end">
              <Button
                data-autofocus
                appearance="neutral"
                hierarchy="plain"
                size="md"
                label="Cancel"
                onClick={() => hideConfirmation("cancel")}
              />
              <Button
                appearance="brand"
                hierarchy="primary"
                size="md"
                label={options.confirmLabel}
                onClick={() => {
                  hideConfirmation("confirm");
                  onConfirm();
                }}
              />
            </Flex>
          </Flex>
        ),
      });
    },
    [hideConfirmation, showConfirmation],
  );
}
