
/**
 * Document types matching the FastAPI document schemas.
 */

export type DocumentStatus =
  | "pending"
  | "processing"
  | "completed"
  | "failed";

export interface DocumentResponse {
  id: string;
  filename: string;
  status: DocumentStatus;
  created_at: string;
}

export interface DocumentDetailResponse extends DocumentResponse {
  chunk_count: number;
}

export interface DocumentUploadResponse extends DocumentDetailResponse {
  message: string;
}

export interface DocumentListResponse {
  documents: DocumentResponse[];
  total: number;
}

export interface DocumentDeleteResponse {
  document_id: string;
  message: string;
}
