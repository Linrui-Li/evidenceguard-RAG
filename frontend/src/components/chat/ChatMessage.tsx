
import { useState } from "react";

import {
  User,
  ShieldCheck,
  ShieldAlert,
  AlertCircle,
  FileText,
  Copy,
  Check,
  Timer,
  Cpu,
} from "lucide-react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type {
  ChatMessage as ChatMessageType,
} from "../../types/chat";

interface ChatMessageProps {
  message: ChatMessageType;

  onSelectCitation: (
    messageId: string,
    citationId: number,
  ) => void;
}

/**
 * Formats pipeline execution time for display.
 */
function formatDuration(milliseconds: number): string {
  return `${(milliseconds / 1000).toFixed(2)}s`;
}

/**
 * Displays user messages, assistant answers and errors.
 */
export default function ChatMessage({
  message,
  onSelectCitation,
}: ChatMessageProps) {
  const [copied, setCopied] = useState(false);

  const [copyError, setCopyError] =
    useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(
        message.content,
      );

      setCopied(true);
      setCopyError(false);
    } catch {
      setCopied(false);
      setCopyError(true);
    }
  }

  if (message.role === "user") {
    return (
      <article className="chat-message chat-message--user">
        <div className="chat-message__bubble">
          {message.content}
        </div>

        <div className="chat-avatar chat-avatar--user">
          <User size={19} aria-hidden="true" />
        </div>
      </article>
    );
  }

  if (message.role === "error") {
    return (
      <article className="chat-message chat-message--assistant">
        <div className="chat-avatar chat-avatar--assistant">
          <ShieldCheck
            size={19}
            aria-hidden="true"
          />
        </div>

        <div className="chat-message__body">
          <div className="chat-message__author">
            EvidenceGuard
          </div>

          <div
            className="chat-notice chat-notice--error"
            role="alert"
          >
            <div className="chat-notice__title">
              <AlertCircle
                size={17}
                aria-hidden="true"
              />
              Request failed
            </div>

            <p>{message.content}</p>
          </div>
        </div>
      </article>
    );
  }

  const response = message.response;

  const isAnswered =
    response.status === "answered";

  const isRefused =
    response.status === "insufficient_evidence";

  return (
    <article className="chat-message chat-message--assistant">
      <div className="chat-avatar chat-avatar--assistant">
        <ShieldCheck
          size={19}
          aria-hidden="true"
        />
      </div>

      <div className="chat-message__body">
        <div className="chat-message__author">
          EvidenceGuard
        </div>

        {isAnswered ? (
          <>
            <div className="markdown-content">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                skipHtml
                components={{
                  img: ({ alt }) => (
                    <span>
                      {alt || "[Image omitted]"}
                    </span>
                  ),
                }}
              >
                {message.content}
              </ReactMarkdown>
            </div>

            {response.citations.length > 0 && (
              <div className="chat-citations">
                <div className="chat-citations__heading">
                  Supporting evidence
                </div>

                {response.citations.map(
                  (citation) => (
                    <button
                      key={citation.citation_id}
                      type="button"
                      className="chat-citation"
                      onClick={() =>
                        onSelectCitation(
                          message.id,
                          citation.citation_id,
                        )
                      }
                    >
                      <FileText
                        size={15}
                        aria-hidden="true"
                      />

                      <span className="chat-citation__source">
                        [{citation.citation_id}]{" "}
                        {citation.source}
                      </span>

                      <span className="chat-citation__pages">
                        {citation.page_numbers.length === 1
                          ? "Page"
                          : "Pages"}{" "}
                        {citation.page_numbers.join(", ")}
                      </span>
                    </button>
                  ),
                )}
              </div>
            )}
          </>
        ) : isRefused ? (
          <div className="chat-notice chat-notice--warning">
            <div className="chat-notice__title">
              <ShieldAlert
                size={17}
                aria-hidden="true"
              />
              Insufficient evidence
            </div>

            <p>{message.content}</p>
          </div>
        ) : (
          <div
            className="chat-notice chat-notice--error"
            role="alert"
          >
            <div className="chat-notice__title">
              <AlertCircle
                size={17}
                aria-hidden="true"
              />
              Answer generation failed
            </div>

            <p>{message.content}</p>
          </div>
        )}

        <div className="chat-message__metadata">
          {isAnswered &&
            response.citations.length > 0 && (
              <span className="chat-message__verified">
                <ShieldCheck
                  size={13}
                  aria-hidden="true"
                />
                Citations validated
              </span>
            )}

          <span className="chat-message__metric">
            <Timer size={13} aria-hidden="true" />
            {formatDuration(
              response.metrics.total_time_ms,
            )}
          </span>

          <span className="chat-message__metric">
            <Cpu size={13} aria-hidden="true" />
            {response.model}
          </span>

          <span className="chat-message__metric">
            {response.citations.length}{" "}
            {response.citations.length === 1
              ? "citation"
              : "citations"}
          </span>

          <button
            type="button"
            className="icon-button chat-copy-button"
            aria-label={
              copied ? "Copy answer again" : "Copy answer"
            }
            title={copied ? "Copied" : "Copy answer"}
            onClick={() => void handleCopy()}
          >
            {copied ? (
              <Check
                size={15}
                aria-hidden="true"
              />
            ) : (
              <Copy
                size={15}
                aria-hidden="true"
              />
            )}
          </button>
        </div>

        {copied && (
          <span
            className="chat-copy-feedback"
            role="status"
          >
            Answer copied.
          </span>
        )}

        {copyError && (
          <span
            className="chat-copy-feedback chat-copy-feedback--error"
            role="alert"
          >
            Unable to copy the answer.
          </span>
        )}
      </div>
    </article>
  );
}
