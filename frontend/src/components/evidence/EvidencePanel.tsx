
import {
  BookOpenCheck,
  FileSearch,
  ShieldAlert,
  AlertCircle,
  Activity,
  ChevronDown,
} from "lucide-react";

import type {
  AssistantMessage,
  GenerationMetricsResponse,
} from "../../types/chat";

import CitationCard from "./CitationCard";

import "../../styles/evidence.css";

interface EvidencePanelProps {
  message: AssistantMessage | null;
  selectedCitationId: number | null;

  onSelectCitation: (
    messageId: string,
    citationId: number,
  ) => void;
}

interface PipelineMetricsProps {
  metrics: GenerationMetricsResponse;
}

/**
 * Formats milliseconds as seconds.
 */
function formatSeconds(milliseconds: number): string {
  return `${(milliseconds / 1000).toFixed(2)}s`;
}

/**
 * Displays measured pipeline execution metrics.
 */
function PipelineMetrics({
  metrics,
}: PipelineMetricsProps) {
  const stages = [
    {
      label: "Retrieval",
      time: metrics.retrieval_time_ms,
    },
    {
      label: "Reranking",
      time: metrics.reranking_time_ms,
    },
    {
      label: "Prompt building",
      time: metrics.prompt_building_time_ms,
    },
    {
      label: "Generation",
      time: metrics.generation_time_ms,
    },
    {
      label: "Validation",
      time: metrics.validation_time_ms,
    },
  ];

  const totalTime = metrics.total_time_ms;

  return (
    <section className="pipeline-metrics">
      <details>
        <summary className="pipeline-metrics__header">
          <Activity
            size={16}
            aria-hidden="true"
          />

          <span>Pipeline performance</span>

          <ChevronDown
            size={15}
            aria-hidden="true"
          />
        </summary>

        <div className="pipeline-metrics__body">
          <div className="pipeline-metrics__total">
            <span>Total pipeline time</span>

            <strong>
              {formatSeconds(totalTime)}
            </strong>
          </div>

          <div className="pipeline-metrics__stages">
            {stages.map((stage) => {
              const percentage =
                totalTime > 0
                  ? Math.min(
                      100,
                      Math.max(
                        0,
                        stage.time / totalTime * 100,
                      ),
                    )
                  : 0;

              return (
                <div
                  key={stage.label}
                  className="pipeline-stage"
                >
                  <div className="pipeline-stage__label">
                    <span>{stage.label}</span>

                    <span>
                      {stage.time > 0 &&
                      stage.time < 10
                        ? `${stage.time.toFixed(2)}ms`
                        : formatSeconds(stage.time)}
                    </span>
                  </div>

                  <div
                    className="pipeline-stage__track"
                    aria-hidden="true"
                  >
                    <div
                      className="pipeline-stage__fill"
                      style={{
                        width: `${percentage}%`,
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <div className="pipeline-metrics__counts">
            <div>
              <span>Retrieved candidates</span>
              <strong>
                {metrics.candidate_count}
              </strong>
            </div>

            <div>
              <span>Reranked evidence</span>
              <strong>
                {metrics.retrieved_evidence_count}
              </strong>
            </div>

            <div>
              <span>Prompt evidence</span>
              <strong>
                {metrics.evidence_count}
              </strong>
            </div>

            <div>
              <span>Validated citations</span>
              <strong>
                {metrics.citation_count}
              </strong>
            </div>
          </div>

          <p className="pipeline-metrics__note">
            Pipeline timings exclude network latency
            and initial model loading.
          </p>
        </div>
      </details>
    </section>
  );
}

/**
 * Displays evidence for the selected assistant answer.
 */
export default function EvidencePanel({
  message,
  selectedCitationId,
  onSelectCitation,
}: EvidencePanelProps) {
  const response = message?.response;

  const citationCount =
    response?.citations.length ?? 0;

  return (
    <aside
      className="evidence-panel"
      aria-label="Supporting evidence"
    >
      <div className="panel-header">
        <h2 className="panel-title">
          <BookOpenCheck
            size={18}
            aria-hidden="true"
          />
          Evidence
        </h2>

        <span className="evidence-count">
          {citationCount}{" "}
          {citationCount === 1
            ? "citation"
            : "citations"}
        </span>
      </div>

      <div className="panel-content evidence-content">
        {!message || !response ? (
          <div className="empty-state">
            <div className="empty-state__icon">
              <FileSearch
                size={28}
                aria-hidden="true"
              />
            </div>

            <h3 className="empty-state__title">
              No evidence selected
            </h3>

            <p className="empty-state__description">
              Ask a question to view supporting
              evidence, source documents and
              retrieval metrics.
            </p>
          </div>
        ) : (
          <>
            <div className="evidence-question">
              <span className="evidence-question__label">
                Question
              </span>

              <p>{response.query}</p>
            </div>

            {response.status ===
              "insufficient_evidence" && (
              <div className="evidence-notice">
                <ShieldAlert
                  size={19}
                  aria-hidden="true"
                />

                <div>
                  <strong>
                    Insufficient evidence
                  </strong>

                  <p>
                    No supporting citations were
                    returned for this answer.
                  </p>
                </div>
              </div>
            )}

            {response.status === "error" && (
              <div className="evidence-notice evidence-notice--error">
                <AlertCircle
                  size={19}
                  aria-hidden="true"
                />

                <div>
                  <strong>
                    Generation failed
                  </strong>

                  <p>
                    A valid evidence-supported
                    response could not be generated.
                  </p>
                </div>
              </div>
            )}

            {response.status === "answered" &&
              citationCount === 0 && (
              <div className="evidence-notice">
                <ShieldAlert
                  size={19}
                  aria-hidden="true"
                />

                <div>
                  <strong>
                    No citations available
                  </strong>

                  <p>
                    The response did not include
                    supporting citations.
                  </p>
                </div>
              </div>
            )}

            {response.citations.map(
              (citation) => (
                <CitationCard
                  key={`${message.id}-${citation.citation_id}`}
                  citation={citation}
                  isSelected={
                    selectedCitationId ===
                    citation.citation_id
                  }
                  onSelect={(citationId) =>
                    onSelectCitation(
                      message.id,
                      citationId,
                    )
                  }
                />
              ),
            )}

            <PipelineMetrics
              metrics={response.metrics}
            />
          </>
        )}
      </div>

      <div className="evidence-footer">
        Citation validation checks source references,
        not factual correctness.
      </div>
    </aside>
  );
}
