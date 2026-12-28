
import {
  Files,
  Layers,
  RefreshCw,
  FolderOpen,
  CheckCircle2,
} from "lucide-react";

import type {
  DocumentResponse,
} from "../../types/document";

import UploadButton from "./UploadButton";
import DocumentCard from "./DocumentCard";

import LoadingSpinner from "../common/LoadingSpinner";
import ErrorMessage from "../common/ErrorMessage";

import "../../styles/documents.css";

interface DocumentSidebarProps {
  documents: DocumentResponse[];
  selectedDocumentId: string | null;

  isLoading: boolean;
  isUploading: boolean;
  deletingDocumentId: string | null;

  error: string | null;
  disabled?: boolean;

  onSelectDocument: (documentId: string | null) => void;
  onUpload: (file: File) => void;
  onDelete: (documentId: string) => void;
  onRefresh: () => void;
  onError: (message: string) => void;
  onDismissError: () => void;
}

/**
 * Main document management sidebar.
 */
export default function DocumentSidebar({
  documents,
  selectedDocumentId,
  isLoading,
  isUploading,
  deletingDocumentId,
  error,
  disabled = false,
  onSelectDocument,
  onUpload,
  onDelete,
  onRefresh,
  onError,
  onDismissError,
}: DocumentSidebarProps) {
  const isBusy =
    disabled ||
    isLoading ||
    isUploading ||
    deletingDocumentId !== null;

  const completedCount = documents.filter(
    (document) => document.status === "completed",
  ).length;

  const isAllSelected = selectedDocumentId === null;

  return (
    <aside
      className="document-sidebar"
      aria-label="Document management"
    >
      <div className="panel-header">
        <h2 className="panel-title">
          <Files size={18} aria-hidden="true" />
          Documents
        </h2>

        <button
          type="button"
          className="icon-button"
          disabled={isBusy}
          onClick={onRefresh}
          aria-label="Refresh documents"
          title="Refresh documents"
        >
          <RefreshCw
            size={16}
            className={
              isLoading ? "spinner-icon" : undefined
            }
            aria-hidden="true"
          />
        </button>
      </div>

      <div className="document-sidebar__toolbar">
        <UploadButton
          isUploading={isUploading}
          disabled={isBusy}
          onUpload={onUpload}
          onError={onError}
        />

        {error && (
          <ErrorMessage
            message={error}
            onDismiss={onDismissError}
          />
        )}
      </div>

      <div className="panel-content document-list">
        <button
          type="button"
          className={[
            "document-scope",
            isAllSelected
              ? "document-scope--selected"
              : "",
          ].filter(Boolean).join(" ")}
          disabled={isBusy}
          aria-pressed={isAllSelected}
          onClick={() => onSelectDocument(null)}
        >
          <Layers size={19} aria-hidden="true" />

          <span className="document-scope__info">
            <strong>All documents</strong>

            <span>
              Search across your library
            </span>
          </span>

          {isAllSelected && (
            <CheckCircle2
              size={16}
              className="document-scope__check"
              aria-hidden="true"
            />
          )}
        </button>

        <div className="document-list__heading">
          <span>
            {documents.length}{" "}
            {documents.length === 1
              ? "document"
              : "documents"}
          </span>

          <span>{completedCount} ready</span>
        </div>

        {isLoading && documents.length === 0 ? (
          <LoadingSpinner message="Loading documents..." />
        ) : documents.length === 0 ? (
          <div className="empty-state">
            <div className="empty-state__icon">
              <FolderOpen
                size={28}
                aria-hidden="true"
              />
            </div>

            <h3 className="empty-state__title">
              No documents
            </h3>

            <p className="empty-state__description">
              Upload a PDF to start asking questions
              about your documents.
            </p>
          </div>
        ) : (
          documents.map((document) => (
            <DocumentCard
              key={document.id}
              document={document}
              isSelected={
                selectedDocumentId === document.id
              }
              isDeleting={
                deletingDocumentId === document.id
              }
              disabled={isBusy}
              onSelect={onSelectDocument}
              onDelete={onDelete}
            />
          ))
        )}
      </div>

      <div className="document-sidebar__footer">
        <span className="document-sidebar__footer-dot" />

        <span>
          PDF · OCR · Tables · Images
        </span>
      </div>
    </aside>
  );
}
