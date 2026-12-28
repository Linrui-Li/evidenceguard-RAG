
/**
 * Chat types matching the FastAPI chat schemas.
 */

export type AnswerStatus =
  | "answered"
  | "insufficient_evidence"
  | "error";

export interface ChatRequest {
  query: string;
  document_id?: string | null;
  top_k?: number;
}

export interface CitationResponse {
  citation_id: number;
  chunk_id: string;
  source: string;
  page_numbers: number[];
  section_title: string;
  content: string;
  content_types: string[];
  relevance_score: number;
  retrieval_score: number;
  retrieval_rank: number;
  rerank_rank: number;
}

export interface GenerationMetricsResponse {
  candidate_count: number;
  retrieved_evidence_count: number;
  evidence_count: number;
  citation_count: number;

  retrieval_time_ms: number;
  reranking_time_ms: number;
  prompt_building_time_ms: number;
  generation_time_ms: number;
  validation_time_ms: number;
  total_time_ms: number;
}

export interface ChatResponse {
  query: string;
  status: AnswerStatus;
  answer: string;
  model: string;
  citations: CitationResponse[];
  metrics: GenerationMetricsResponse;
  error_code: string | null;
}

/**
 * Frontend-only conversation message types.
 */

interface BaseMessage {
  id: string;
  content: string;
  createdAt: string;
}

export interface UserMessage extends BaseMessage {
  role: "user";
}

export interface AssistantMessage extends BaseMessage {
  role: "assistant";
  response: ChatResponse;
}

export interface ErrorMessage extends BaseMessage {
  role: "error";
}

export type ChatMessage =
  | UserMessage
  | AssistantMessage
  | ErrorMessage;
