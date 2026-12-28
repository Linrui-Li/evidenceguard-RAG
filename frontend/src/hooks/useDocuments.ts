
import {
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  listDocuments,
  uploadDocument,
  deleteDocument,
} from "../api/documents";

import type {
  DocumentResponse,
} from "../types/document";

/**
 * Converts an unknown error into a readable message.
 */
function getErrorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : "An unexpected document operation error occurred.";
}

/**
 * Manages document state, selection and API operations.
 */
export default function useDocuments() {
  const [documents, setDocuments] =
    useState<DocumentResponse[]>([]);

  const [
    selectedDocumentId,
    setSelectedDocumentId,
  ] = useState<string | null>(null);

  const [isLoading, setIsLoading] =
    useState(true);

  const [isUploading, setIsUploading] =
    useState(false);

  const [
    deletingDocumentId,
    setDeletingDocumentId,
  ] = useState<string | null>(null);

  const [error, setError] =
    useState<string | null>(null);

  const operationRef =
    useRef<AbortController | null>(null);

  /**
   * Prevents overlapping document operations.
   */
  const beginOperation = useCallback(() => {
    if (operationRef.current) {
      return null;
    }

    const controller = new AbortController();

    operationRef.current = controller;

    return controller;
  }, []);

  /**
   * Releases the active operation lock.
   */
  const finishOperation = useCallback(
    (controller: AbortController) => {
      if (operationRef.current === controller) {
        operationRef.current = null;
      }
    },
    [],
  );

  /**
   * Updates the document list and reconciles selection.
   */
  const applyDocuments = useCallback(
    (items: DocumentResponse[]) => {
      setDocuments(items);

      setSelectedDocumentId((currentId) => {
        if (currentId === null) {
          return null;
        }

        const selected = items.find(
          (document) =>
            document.id === currentId &&
            document.status === "completed",
        );

        return selected ? currentId : null;
      });
    },
    [],
  );

  /**
   * Retrieves the latest document list.
   */
  const refreshDocuments = useCallback(async () => {
    const controller = beginOperation();

    if (!controller) {
      return;
    }

    setIsLoading(true);
    setError(null);

    try {
      const response = await listDocuments(
        controller.signal,
      );

      if (!controller.signal.aborted) {
        applyDocuments(response.documents);
      }
    } catch (requestError: unknown) {
      if (!controller.signal.aborted) {
        setError(getErrorMessage(requestError));
      }
    } finally {
      if (!controller.signal.aborted) {
        setIsLoading(false);
      }

      finishOperation(controller);
    }
  }, [
    beginOperation,
    finishOperation,
    applyDocuments,
  ]);

  /**
   * Loads documents when the hook is mounted.
   */
  useEffect(() => {
    void refreshDocuments();

    return () => {
      operationRef.current?.abort();
      operationRef.current = null;
    };
  }, [refreshDocuments]);

  /**
   * Selects a completed document or all documents.
   */
  function selectDocument(
    documentId: string | null,
  ) {
    if (operationRef.current) {
      return;
    }

    if (documentId === null) {
      setSelectedDocumentId(null);
      return;
    }

    const document = documents.find(
      (item) =>
        item.id === documentId &&
        item.status === "completed",
    );

    if (document) {
      setSelectedDocumentId(documentId);
    }
  }

  /**
   * Uploads a PDF and synchronises the document list.
   */
  async function uploadFile(file: File) {
    const controller = beginOperation();

    if (!controller) {
      return;
    }

    setIsUploading(true);
    setError(null);

    let operationError: string | null = null;

    try {
      const uploaded = await uploadDocument(
        file,
        controller.signal,
      );

      if (!controller.signal.aborted) {
        const document: DocumentResponse = {
          id: uploaded.id,
          filename: uploaded.filename,
          status: uploaded.status,
          created_at: uploaded.created_at,
        };

        setDocuments((current) => [
          document,
          ...current.filter(
            (item) => item.id !== document.id,
          ),
        ]);

        if (document.status === "completed") {
          setSelectedDocumentId(document.id);
        }
      }
    } catch (requestError: unknown) {
      operationError = getErrorMessage(
        requestError,
      );
    } finally {
      if (!controller.signal.aborted) {
        try {
          const response = await listDocuments(
            controller.signal,
          );

          if (!controller.signal.aborted) {
            applyDocuments(response.documents);
          }
        } catch (refreshError: unknown) {
          const refreshMessage =
            `Unable to refresh documents: ${
              getErrorMessage(refreshError)
            }`;

          operationError = operationError
            ? `${operationError} ${refreshMessage}`
            : refreshMessage;
        }
      }

      if (!controller.signal.aborted) {
        setError(operationError);
        setIsUploading(false);
      }

      finishOperation(controller);
    }
  }

  /**
   * Deletes a document and synchronises local state.
   */
  async function removeDocument(
    documentId: string,
  ) {
    const document = documents.find(
      (item) => item.id === documentId,
    );

    if (
      !document ||
      (
        document.status !== "completed" &&
        document.status !== "failed"
      )
    ) {
      return;
    }

    const controller = beginOperation();

    if (!controller) {
      return;
    }

    setDeletingDocumentId(documentId);
    setError(null);

    let operationError: string | null = null;

    try {
      await deleteDocument(
        documentId,
        controller.signal,
      );

      if (!controller.signal.aborted) {
        setDocuments((current) =>
          current.filter(
            (item) => item.id !== documentId,
          ),
        );

        setSelectedDocumentId((currentId) =>
          currentId === documentId
            ? null
            : currentId,
        );
      }
    } catch (requestError: unknown) {
      operationError = getErrorMessage(
        requestError,
      );
    } finally {
      if (!controller.signal.aborted) {
        try {
          const response = await listDocuments(
            controller.signal,
          );

          if (!controller.signal.aborted) {
            applyDocuments(response.documents);
          }
        } catch (refreshError: unknown) {
          const refreshMessage =
            `Unable to refresh documents: ${
              getErrorMessage(refreshError)
            }`;

          operationError = operationError
            ? `${operationError} ${refreshMessage}`
            : refreshMessage;
        }
      }

      if (!controller.signal.aborted) {
        setError(operationError);
        setDeletingDocumentId(null);
      }

      finishOperation(controller);
    }
  }

  /**
   * Clears the current document error.
   */
  function dismissError() {
    setError(null);
  }

  const selectedDocument =
    documents.find(
      (document) =>
        document.id === selectedDocumentId &&
        document.status === "completed",
    ) ?? null;

  const completedCount = documents.filter(
    (document) => document.status === "completed",
  ).length;

  const isBusy =
    isLoading ||
    isUploading ||
    deletingDocumentId !== null;

  return {
    documents,
    selectedDocumentId,
    selectedDocument,
    completedCount,

    isLoading,
    isUploading,
    deletingDocumentId,
    isBusy,

    error,
    setError,
    dismissError,

    refreshDocuments,
    selectDocument,
    uploadFile,
    removeDocument,
  };
}
