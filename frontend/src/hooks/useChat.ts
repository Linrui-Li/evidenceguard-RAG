
import {
  useEffect,
  useRef,
  useState,
} from "react";

import { askQuestion } from "../api/chat";
import { ApiError } from "../api/client";

import type {
  ChatMessage,
  ChatResponse,
  UserMessage,
  AssistantMessage,
  ErrorMessage,
} from "../types/chat";

const MAX_QUERY_LENGTH = 2000;
const DEFAULT_TOP_K = 5;

const METRIC_KEYS = [
  "candidate_count",
  "retrieved_evidence_count",
  "evidence_count",
  "citation_count",
  "retrieval_time_ms",
  "reranking_time_ms",
  "prompt_building_time_ms",
  "generation_time_ms",
  "validation_time_ms",
  "total_time_ms",
] as const;

/**
 * Checks whether a value is a non-null record.
 */
function isRecord(
  value: unknown,
): value is Record<string, unknown> {
  return (
    typeof value === "object" &&
    value !== null &&
    !Array.isArray(value)
  );
}

/**
 * Checks whether a value is a non-negative finite number.
 */
function isNonNegativeNumber(
  value: unknown,
): value is number {
  return (
    typeof value === "number" &&
    Number.isFinite(value) &&
    value >= 0
  );
}

/**
 * Recognises a structured generation error returned
 * by the backend with HTTP status 500.
 */
function isStructuredChatError(
  value: unknown,
): value is ChatResponse {
  if (!isRecord(value)) {
    return false;
  }

  if (
    value.status !== "error" ||
    typeof value.query !== "string" ||
    typeof value.answer !== "string" ||
    typeof value.model !== "string" ||
    !Array.isArray(value.citations) ||
    value.citations.length !== 0 ||
    !(
      value.error_code === null ||
      typeof value.error_code === "string"
    )
  ) {
    return false;
  }

  const metrics = value.metrics;

  if (!isRecord(metrics)) {
    return false;
  }

  return METRIC_KEYS.every((key) =>
    isNonNegativeNumber(metrics[key]),
  );
}

/**
 * Converts an unknown request error into a readable message.
 */
function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected chat request error occurred.";
}

/**
 * Creates an assistant message from a backend response.
 */
function createAssistantMessage(
  response: ChatResponse,
): AssistantMessage {
  return {
    id: crypto.randomUUID(),
    role: "assistant",
    content: response.answer,
    createdAt: new Date().toISOString(),
    response,
  };
}

/**
 * Creates a frontend request error message.
 */
function createErrorMessage(
  content: string,
): ErrorMessage {
  return {
    id: crypto.randomUUID(),
    role: "error",
    content,
    createdAt: new Date().toISOString(),
  };
}

/**
 * Manages chat requests, conversation history
 * and evidence selection.
 */
export default function useChat() {
  const [messages, setMessages] =
    useState<ChatMessage[]>([]);

  const [isGenerating, setIsGenerating] =
    useState(false);

  const [
    selectedMessageId,
    setSelectedMessageId,
  ] = useState<string | null>(null);

  const [
    selectedCitationId,
    setSelectedCitationId,
  ] = useState<number | null>(null);

  const requestRef =
    useRef<AbortController | null>(null);

  /**
   * Cancels the browser request when the hook unmounts.
   */
  useEffect(() => {
    return () => {
      requestRef.current?.abort();
      requestRef.current = null;
    };
  }, []);

  /**
   * Adds an assistant response and selects its evidence.
   */
  function appendAssistantResponse(
    response: ChatResponse,
  ) {
    const message = createAssistantMessage(
      response,
    );

    setMessages((current) => [
      ...current,
      message,
    ]);

    setSelectedMessageId(message.id);

    setSelectedCitationId(
      response.citations[0]?.citation_id ?? null,
    );
  }

  /**
   * Sends an independent evidence-grounded question.
   */
  async function sendMessage(
    query: string,
    documentId: string | null = null,
  ): Promise<void> {
    const trimmedQuery = query.trim();

    if (
      !trimmedQuery ||
      trimmedQuery.length > MAX_QUERY_LENGTH ||
      requestRef.current
    ) {
      return;
    }

    const controller = new AbortController();

    requestRef.current = controller;

    const userMessage: UserMessage = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmedQuery,
      createdAt: new Date().toISOString(),
    };

    setMessages((current) => [
      ...current,
      userMessage,
    ]);

    setIsGenerating(true);
    setSelectedMessageId(null);
    setSelectedCitationId(null);

    try {
      const response = await askQuestion(
        {
          query: trimmedQuery,
          document_id: documentId,
          top_k: DEFAULT_TOP_K,
        },
        controller.signal,
      );

      if (controller.signal.aborted) {
        return;
      }

      appendAssistantResponse(response);
    } catch (requestError: unknown) {
      if (controller.signal.aborted) {
        return;
      }

      if (
        requestError instanceof ApiError &&
        requestError.status === 500 &&
        isStructuredChatError(
          requestError.details,
        )
      ) {
        appendAssistantResponse(
          requestError.details,
        );
      } else {
        const errorMessage = createErrorMessage(
          getErrorMessage(requestError),
        );

        setMessages((current) => [
          ...current,
          errorMessage,
        ]);

        setSelectedMessageId(null);
        setSelectedCitationId(null);
      }
    } finally {
      if (requestRef.current === controller) {
        requestRef.current = null;

        if (!controller.signal.aborted) {
          setIsGenerating(false);
        }
      }
    }
  }

  /**
   * Selects a citation from a specific assistant message.
   */
  function selectCitation(
    messageId: string,
    citationId: number,
  ) {
    const message = messages.find(
      (item): item is AssistantMessage =>
        item.id === messageId &&
        item.role === "assistant",
    );

    if (!message) {
      return;
    }

    const citationExists =
      message.response.citations.some(
        (citation) =>
          citation.citation_id === citationId,
      );

    if (!citationExists) {
      return;
    }

    setSelectedMessageId(messageId);
    setSelectedCitationId(citationId);
  }

  /**
   * Clears local conversation history and evidence.
   */
  function clearChat() {
    if (requestRef.current) {
      return;
    }

    setMessages([]);
    setSelectedMessageId(null);
    setSelectedCitationId(null);
  }

  const selectedMessage =
    messages.find(
      (message): message is AssistantMessage =>
        message.id === selectedMessageId &&
        message.role === "assistant",
    ) ?? null;

  return {
    messages,
    isGenerating,

    selectedMessageId,
    selectedMessage,
    selectedCitationId,

    sendMessage,
    selectCitation,
    clearChat,
  };
}
