
import { useState } from "react";

import type {
  FormEvent,
  KeyboardEvent,
} from "react";

import {
  Send,
  LoaderCircle,
} from "lucide-react";

const MAX_QUERY_LENGTH = 2000;

interface ChatInputProps {
  isGenerating: boolean;
  disabled?: boolean;
  disabledReason?: string;
  onSubmit: (query: string) => void;
}

/**
 * Provides question input and client-side validation.
 */
export default function ChatInput({
  isGenerating,
  disabled = false,
  disabledReason,
  onSubmit,
}: ChatInputProps) {
  const [query, setQuery] = useState("");

  const trimmedQuery = query.trim();

  const canSubmit =
    !disabled &&
    !isGenerating &&
    trimmedQuery.length > 0 &&
    query.length <= MAX_QUERY_LENGTH;

  function submitQuery() {
    if (!canSubmit) {
      return;
    }

    onSubmit(trimmedQuery);
    setQuery("");
  }

  function handleSubmit(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault();
    submitQuery();
  }

  function handleKeyDown(
    event: KeyboardEvent<HTMLTextAreaElement>,
  ) {
    // Avoid submitting while an IME is composing text.
    if (event.nativeEvent.isComposing) {
      return;
    }

    if (
      event.key === "Enter" &&
      !event.shiftKey
    ) {
      event.preventDefault();
      submitQuery();
    }
  }

  return (
    <div className="chat-input-area">
      <form
        className="chat-input"
        onSubmit={handleSubmit}
      >
        <textarea
          className="chat-input__textarea"
          value={query}
          maxLength={MAX_QUERY_LENGTH}
          rows={3}
          disabled={disabled || isGenerating}
          aria-label="Ask a question"
          placeholder={
            isGenerating
              ? "Generating an evidence-grounded answer..."
              : disabled
                ? disabledReason || "Chat is unavailable."
                : "Ask a question about your documents..."
          }
          onChange={(event) =>
            setQuery(event.target.value)
          }
          onKeyDown={handleKeyDown}
        />

        <div className="chat-input__toolbar">
          <div className="chat-input__details">
            <span className="chat-input__counter">
              {query.length} / {MAX_QUERY_LENGTH}
            </span>

            <span className="chat-input__keyboard-hint">
              Enter to send · Shift+Enter for a new line
            </span>
          </div>

          <button
            type="submit"
            className="button button--primary"
            disabled={!canSubmit}
            aria-busy={isGenerating}
          >
            {isGenerating ? (
              <>
                <LoaderCircle
                  size={16}
                  className="spinner-icon chat-send-spinner"
                  aria-hidden="true"
                />
                Generating
              </>
            ) : (
              <>
                <Send
                  size={16}
                  aria-hidden="true"
                />
                Send
              </>
            )}
          </button>
        </div>
      </form>

      <p className="chat-input__disclaimer">
        Answers are based on retrieved document evidence.
        Verify important information against the original
        source.
      </p>
    </div>
  );
}
