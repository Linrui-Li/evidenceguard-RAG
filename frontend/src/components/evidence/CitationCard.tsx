
import { useEffect, useRef } from "react";

import {
  FileText,
  BookOpen,
  ChevronDown,
  Layers,
} from "lucide-react";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import type {
  CitationResponse,
} from "../../types/chat";

interface CitationCardProps {
  citation: CitationResponse;
  isSelected: boolean;
  onSelect: (citationId: number) => void;
}

/**
 * Formats a retrieval or relevance score.
 */
function formatScore(score: number): string {
  if (!Number.isFinite(score)) {
    return "N/A";
  }

  if (score !== 0 && Math.abs(score) < 0.0001) {
    return score.toExponential(2);
  }

  return score.toFixed(4);
}

/**
 * Formats a list of page numbers.
 */
function formatPages(pages: number[]): string {
  if (pages.length === 0) {
    return "Page unavailable";
  }

  const label = pages.length === 1
    ? "Page"
    : "Pages";

  return `${label} ${pages.join(", ")}`;
}

/**
 * Displays source evidence and retrieval metadata.
 */
export default function CitationCard({
  citation,
  isSelected,
  onSelect,
}: CitationCardProps) {
  const cardRef = useRef<HTMLElement>(null);

  useEffect(() => {
    if (isSelected) {
      cardRef.current?.scrollIntoView({
        block: "nearest",
        behavior: "instant",
      });
    }
  }, [isSelected]);

  return (
    <article
      ref={cardRef}
      className={[
        "citation-card",
        isSelected
          ? "citation-card--selected"
          : "",
      ].filter(Boolean).join(" ")}
    >
      <button
        type="button"
        className="citation-card__header"
        aria-pressed={isSelected}
        onClick={() =>
          onSelect(citation.citation_id)
        }
      >
        <span className="citation-card__number">
          [{citation.citation_id}]
        </span>

        <span className="citation-card__identity">
          <span
            className="citation-card__source"
            title={citation.source}
          >
            {citation.source}
          </span>

          <span className="citation-card__pages">
            <FileText
              size={12}
              aria-hidden="true"
            />

            {formatPages(citation.page_numbers)}
          </span>
        </span>
      </button>

      {citation.section_title && (
        <div className="citation-card__section">
          <BookOpen
            size={13}
            aria-hidden="true"
          />

          <span>{citation.section_title}</span>
        </div>
      )}

      {citation.content_types.length > 0 && (
        <div className="citation-card__types">
          <Layers
            size={13}
            aria-hidden="true"
          />

          {citation.content_types.map((type) => (
            <span
              key={type}
              className="citation-type"
            >
              {type}
            </span>
          ))}
        </div>
      )}

      <details
        className="citation-card__details"
        open={isSelected}
      >
        <summary>
          <span>Original evidence</span>

          <ChevronDown
            size={15}
            aria-hidden="true"
          />
        </summary>

        <div className="citation-card__content markdown-content">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            skipHtml
            components={{
              img: ({ alt }) => (
                <span>
                  {alt || "[Image omitted]"}
                </span>
              ),
              a: ({ children }) => (
                <span>{children}</span>
              ),
            }}
          >
            {citation.content}
          </ReactMarkdown>
        </div>
      </details>

      <div className="citation-card__metrics">
        <div className="citation-metric">
          <span
            className="citation-metric__label"
            title="Cross-encoder relevance score, not a probability of correctness."
          >
            Relevance score
          </span>

          <strong className="citation-metric__value citation-metric__value--primary">
            {formatScore(
              citation.relevance_score,
            )}
          </strong>
        </div>

        <div className="citation-metric">
          <span
            className="citation-metric__label"
            title="Reciprocal rank fusion score from hybrid retrieval."
          >
            RRF score
          </span>

          <strong className="citation-metric__value">
            {formatScore(
              citation.retrieval_score,
            )}
          </strong>
        </div>

        <div className="citation-metric">
          <span className="citation-metric__label">
            Retrieval rank
          </span>

          <strong className="citation-metric__value">
            #{citation.retrieval_rank}
          </strong>
        </div>

        <div className="citation-metric">
          <span className="citation-metric__label">
            Rerank rank
          </span>

          <strong className="citation-metric__value">
            #{citation.rerank_rank}
          </strong>
        </div>
      </div>

      <div
        className="citation-card__chunk"
        title={citation.chunk_id}
      >
        Chunk: {citation.chunk_id}
      </div>
    </article>
  );
}
