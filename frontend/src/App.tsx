
import { useEffect, useState } from "react";

import { checkHealth } from "./api/client";

import useDocuments from "./hooks/useDocuments";
import useChat from "./hooks/useChat";

import Header from "./components/layout/Header";
import StatusBar from "./components/layout/StatusBar";

import type {
  ConnectionStatus,
} from "./components/layout/StatusBar";

import DocumentSidebar from "./components/documents/DocumentSidebar";
import ChatPanel from "./components/chat/ChatPanel";
import EvidencePanel from "./components/evidence/EvidencePanel";

const HEALTH_CHECK_INTERVAL_MS = 30_000;

/**
 * Root application component.
 *
 * Coordinates document management, chat requests,
 * evidence selection and backend connectivity.
 */
export default function App() {
  const documents = useDocuments();
  const chat = useChat();

  const [
    connectionStatus,
    setConnectionStatus,
  ] = useState<ConnectionStatus>("checking");

  /**
   * Periodically checks backend connectivity.
   */
  useEffect(() => {
    const controller = new AbortController();

    let isChecking = false;

    async function verifyConnection() {
      if (
        isChecking ||
        controller.signal.aborted
      ) {
        return;
      }

      isChecking = true;

      try {
        const response = await checkHealth(
          controller.signal,
        );

        if (!controller.signal.aborted) {
          setConnectionStatus(
            response.status === "healthy"
              ? "connected"
              : "disconnected",
          );
        }
      } catch {
        if (!controller.signal.aborted) {
          setConnectionStatus("disconnected");
        }
      } finally {
        isChecking = false;
      }
    }

    void verifyConnection();

    const intervalId = window.setInterval(
      () => void verifyConnection(),
      HEALTH_CHECK_INTERVAL_MS,
    );

    return () => {
      controller.abort();
      window.clearInterval(intervalId);
    };
  }, []);

  const isConnected =
    connectionStatus === "connected";

  const documentActionsDisabled =
    chat.isGenerating || !isConnected;

  /**
   * Determines why chat is currently unavailable.
   */
  let chatDisabledReason: string | undefined;

  if (connectionStatus === "checking") {
    chatDisabledReason =
      "Checking backend connection...";
  } else if (!isConnected) {
    chatDisabledReason =
      "Backend is disconnected.";
  } else if (documents.isLoading) {
    chatDisabledReason =
      "Loading documents...";
  } else if (documents.isUploading) {
    chatDisabledReason =
      "Please wait for document processing to finish.";
  } else if (
    documents.deletingDocumentId !== null
  ) {
    chatDisabledReason =
      "Please wait for document deletion to finish.";
  } else if (documents.completedCount === 0) {
    chatDisabledReason =
      "Upload a PDF document to start asking questions.";
  }

  const isChatDisabled =
    chatDisabledReason !== undefined;

  /**
   * Submits a question using the current document scope.
   */
  function handleSubmitQuestion(query: string) {
    if (
      isChatDisabled ||
      chat.isGenerating
    ) {
      return;
    }

    void chat.sendMessage(
      query,
      documents.selectedDocumentId,
    );
  }

  /**
   * Uploads a document when no conflicting
   * operation is running.
   */
  function handleUpload(file: File) {
    if (
      documentActionsDisabled ||
      documents.isBusy
    ) {
      return;
    }

    void documents.uploadFile(file);
  }

  /**
   * Deletes a document when chat is idle.
   */
  function handleDelete(documentId: string) {
    if (
      documentActionsDisabled ||
      documents.isBusy
    ) {
      return;
    }

    void documents.removeDocument(documentId);
  }

  /**
   * Changes the document search scope.
   */
  function handleSelectDocument(
    documentId: string | null,
  ) {
    if (
      documentActionsDisabled ||
      documents.isBusy
    ) {
      return;
    }

    documents.selectDocument(documentId);
  }

  /**
   * Refreshes the document list.
   */
  function handleRefreshDocuments() {
    if (
      documentActionsDisabled ||
      documents.isBusy
    ) {
      return;
    }

    void documents.refreshDocuments();
  }

  return (
    <div className="app-shell">
      <Header />

      <div className="app-workspace">
        <DocumentSidebar
          documents={documents.documents}
          selectedDocumentId={
            documents.selectedDocumentId
          }
          isLoading={documents.isLoading}
          isUploading={documents.isUploading}
          deletingDocumentId={
            documents.deletingDocumentId
          }
          error={documents.error}
          disabled={documentActionsDisabled}
          onSelectDocument={handleSelectDocument}
          onUpload={handleUpload}
          onDelete={handleDelete}
          onRefresh={handleRefreshDocuments}
          onError={documents.setError}
          onDismissError={documents.dismissError}
        />

        <ChatPanel
          messages={chat.messages}
          selectedDocumentName={
            documents.selectedDocument?.filename ??
            null
          }
          isGenerating={chat.isGenerating}
          disabled={isChatDisabled}
          disabledReason={chatDisabledReason}
          onSubmit={handleSubmitQuestion}
          onClearChat={chat.clearChat}
          onSelectCitation={chat.selectCitation}
        />

        <EvidencePanel
          message={chat.selectedMessage}
          selectedCitationId={
            chat.selectedCitationId
          }
          onSelectCitation={chat.selectCitation}
        />
      </div>

      <StatusBar
        connectionStatus={connectionStatus}
        documentCount={documents.documents.length}
      />
    </div>
  );
}
