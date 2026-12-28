
import { useState } from "react";

import {
  FileText,
  CheckCircle2,
  Clock3,
  LoaderCircle,
  AlertCircle,
  Trash2,
} from "lucide-react";

import type {
  DocumentResponse,
  DocumentStatus,
} from "../../types/document";

interface DocumentCardProps {
  document: DocumentResponse;
  isSelected: boolean;
  isDeleting: boolean;
  disabled?: boolean;
  onSelect: (documentId: string) => void;
  onDelete: (documentId: string) => void;
}

const STATUS_CONFIG = {
  pending: {
    label: "Pending",
    icon: Clock3,
  },
  processing: {
    label: "Processing",
    icon: LoaderCircle,
  },
  completed: {
    label: "Ready",
    icon: CheckCircle2,
  },
  failed: {
    label: "Failed",
    icon: AlertCircle,
  },
} satisfies Record<
  DocumentStatus,
  { label: string; icon: typeof FileText }
>;

/**
 * Formats an ISO date for display.
 */
function formatDate(value: string): string {
  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Unknown date";
  }

  return new Intl.DateTimeFormat("en-AU", {
    day: "numeric",
    month: "short",
    year: "numeric",
  }).format(date);
}

/**
 * Displays a document and its available actions.
 */
export default function DocumentCard({
  document,
  isSelected,
  isDeleting,
  disabled = false,
  onSelect,
  onDelete,
}: DocumentCardProps) {
  const [confirmDelete, setConfirmDelete] =
    useState(false);

  const status = STATUS_CONFIG[document.status];
  const StatusIcon = status.icon;

  const canSelect =
    document.status === "completed" &&
    !disabled &&
    !isDeleting;

  const canDelete =
    (document.status === "completed" ||
      document.status === "failed") &&
    !disabled &&
    !isDeleting;

  function handleDelete() {
    setConfirmDelete(false);
    onDelete(document.id);
  }

  return (
    <article
      className={[
        "document-card",
        isSelected ? "document-card--selected" : "",
      ].filter(Boolean).join(" ")}
    >
      <div className="document-card__main">
        <button
          type="button"
          className="document-card__select"
          disabled={!canSelect}
          aria-pressed={isSelected}
          onClick={() => onSelect(document.id)}
        >
          <div className="document-card__icon">
            <FileText size={20} aria-hidden="true" />
          </div>

          <div className="document-card__info">
            <span
              className="document-card__name"
              title={document.filename}
            >
              {document.filename}
            </span>

            <span
              className={`document-status document-status--${document.status}`}
            >
              <StatusIcon
                size={12}
                className={
                  document.status === "processing"
                    ? "spinner-icon"
                    : undefined
                }
                aria-hidden="true"
              />

              {status.label}
            </span>

            <span className="document-card__date">
              {formatDate(document.created_at)}
            </span>
          </div>
        </button>

        <button
          type="button"
          className="icon-button document-card__delete"
          disabled={!canDelete}
          aria-label={`Delete ${document.filename}`}
          aria-expanded={confirmDelete}
          title="Delete document"
          onClick={() =>
            setConfirmDelete((current) => !current)
          }
        >
          {isDeleting ? (
            <LoaderCircle
              size={16}
              className="spinner-icon"
              aria-hidden="true"
            />
          ) : (
            <Trash2 size={16} aria-hidden="true" />
          )}
        </button>
      </div>

      {confirmDelete && (
        <div className="document-card__confirmation">
          <p>
            Delete this document and its indexed evidence?
          </p>

          <div className="document-card__actions">
            <button
              type="button"
              className="button button--secondary"
              onClick={() => setConfirmDelete(false)}
            >
              Cancel
            </button>

            <button
              type="button"
              className="button button--danger"
              disabled={!canDelete}
              onClick={handleDelete}
            >
              Delete
            </button>
          </div>
        </div>
      )}
    </article>
  );
}
