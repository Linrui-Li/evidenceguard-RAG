
import { useEffect, useRef } from "react";

import {
  MessageSquare,
  ShieldCheck,
  FileText,
  Layers,
  Trash2,
  BookOpen,
} from "lucide-react";

import type {
  ChatMessage as ChatMessageType,
} from "../../types/chat";

import ChatInput from "./ChatInput";
import ChatMessage from "./ChatMessage";

import LoadingSpinner from "../common/LoadingSpinner";

import "../../styles/chat.css";

interface ChatPanelProps {
  messages: ChatMessageType[];

  selectedDocumentName: string | null;

  isGenerating: boolean;

  disabled?: boolean;

  disabledReason?: string;

  onSubmit: (query: string) => void;

  onClearChat: () => void;

  onSelectCitation: (
    messageId: string,
    citationId: number,
  ) => void;
}

const EXAMPLE_QUESTIONS = [
  "Summarise the key points in this document.",
  "What are the main findings?",
  "What requirements are specified?",
];

/**
 * Main evidence-grounded chat workspace.
 */
export default function ChatPanel({
  messages,
  selectedDocumentName,
  isGenerating,
  disabled = false,
  disabledReason,
  onSubmit,
  onClearChat,
  onSelectCitation,
}: ChatPanelProps) {
  const scrollContainerRef =
    useRef<HTMLDivElement>(null);

  const hasMessages = messages.length > 0;

  const canAsk =
    !disabled && !isGenerating;

  useEffect(() => {
    const container = scrollContainerRef.current;

    if (container) {
      container.scrollTop = container.scrollHeight;
    }
  }, [messages, isGenerating]);

  return (
    <main
      className="chat-panel"
      aria-label="AI chat workspace"
    >
      <div className="panel-header">
        <h2 className="panel-title">
          <MessageSquare
            size={18}
            aria-hidden="true"
          />
          AI Assistant
        </h2>

        <button
          type="button"
          className="button button--secondary chat-clear-button"
          disabled={
            !hasMessages || isGenerating
          }
          onClick={onClearChat}
        >
          <Trash2
            size={14}
            aria-hidden="true"
          />
          Clear chat
        </button>
      </div>

      <div className="chat-scope">
        {selectedDocumentName ? (
          <FileText
            size={15}
            aria-hidden="true"
          />
        ) : (
          <Layers
            size={15}
            aria-hidden="true"
          />
        )}

        <span>Searching:</span>

        <strong
          className="chat-scope__name"
          title={
            selectedDocumentName ||
            "All documents"
          }
        >
          {selectedDocumentName ||
            "All documents"}
        </strong>
      </div>

      <div
        ref={scrollContainerRef}
        className="chat-messages"
        role="log"
        aria-label="Conversation"
        aria-live="polite"
      >
        {!hasMessages && !isGenerating ? (
          <div className="chat-welcome">
            <div className="chat-welcome__icon">
              <ShieldCheck
                size={38}
                aria-hidden="true"
              />
            </div>

            <h2>Ask with evidence.</h2>

            <p>
              Explore your documents using AI-powered
              retrieval and evidence-grounded answers.
              Every supported answer includes references
              to its source material.
            </p>

            <div className="chat-welcome__examples">
              <div className="chat-welcome__label">
                <BookOpen
                  size={15}
                  aria-hidden="true"
                />
                Try asking
              </div>

              {EXAMPLE_QUESTIONS.map(
                (question) => (
                  <button
                    key={question}
                    type="button"
                    className="chat-example"
                    disabled={!canAsk}
                    onClick={() =>
                      onSubmit(question)
                    }
                  >
                    {question}
                  </button>
                ),
              )}
            </div>
          </div>
        ) : (
          messages.map((message) => (
            <ChatMessage
              key={message.id}
              message={message}
              onSelectCitation={
                onSelectCitation
              }
            />
          ))
        )}

        {isGenerating && (
          <div className="chat-generating">
            <div className="chat-avatar chat-avatar--assistant">
              <ShieldCheck
                size={19}
                aria-hidden="true"
              />
            </div>

            <div className="chat-generating__content">
              <LoadingSpinner
                message="Searching evidence and generating an answer..."
                size={18}
              />

              <p>
                Complex documents and local AI models
                may require additional processing time.
              </p>
            </div>
          </div>
        )}
      </div>

      <ChatInput
        isGenerating={isGenerating}
        disabled={disabled}
        disabledReason={disabledReason}
        onSubmit={onSubmit}
      />
    </main>
  );
}
