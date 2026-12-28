
/**
 * Evidence-grounded chat API.
 */

import { apiRequest } from "./client";

import type {
  ChatRequest,
  ChatResponse,
} from "../types/chat";

const CHAT_PATH = "/api/chat";

const CHAT_TIMEOUT_MS = 300_000;

/**
 * Sends a question to the RAG pipeline.
 */
export function askQuestion(
  request: ChatRequest,
  signal?: AbortSignal,
): Promise<ChatResponse> {
  return apiRequest<ChatResponse>(CHAT_PATH, {
    method: "POST",
    body: JSON.stringify(request),
    timeoutMs: CHAT_TIMEOUT_MS,
    signal,
  });
}
