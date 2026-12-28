
/**
 * Document management API.
 */

import { apiRequest } from "./client";

import type {
  DocumentListResponse,
  DocumentDetailResponse,
  DocumentUploadResponse,
  DocumentDeleteResponse,
} from "../types/document";

const DOCUMENTS_PATH = "/api/documents";

const UPLOAD_TIMEOUT_MS = 600_000;

/**
 * Retrieves all documents.
 */
export function listDocuments(
  signal?: AbortSignal,
): Promise<DocumentListResponse> {
  return apiRequest<DocumentListResponse>(
    DOCUMENTS_PATH,
    {
      method: "GET",
      signal,
    },
  );
}

/**
 * Retrieves details for a specific document.
 */
export function getDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentDetailResponse> {
  return apiRequest<DocumentDetailResponse>(
    `${DOCUMENTS_PATH}/${encodeURIComponent(documentId)}`,
    {
      method: "GET",
      signal,
    },
  );
}

/**
 * Uploads and processes a PDF document.
 */
export function uploadDocument(
  file: File,
  signal?: AbortSignal,
): Promise<DocumentUploadResponse> {
  const formData = new FormData();

  formData.append("file", file);

  return apiRequest<DocumentUploadResponse>(
    `${DOCUMENTS_PATH}/upload`,
    {
      method: "POST",
      body: formData,
      timeoutMs: UPLOAD_TIMEOUT_MS,
      signal,
    },
  );
}

/**
 * Deletes a document and its associated chunks.
 */
export function deleteDocument(
  documentId: string,
  signal?: AbortSignal,
): Promise<DocumentDeleteResponse> {
  return apiRequest<DocumentDeleteResponse>(
    `${DOCUMENTS_PATH}/${encodeURIComponent(documentId)}`,
    {
      method: "DELETE",
      signal,
    },
  );
}
