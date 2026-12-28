
import { ShieldCheck } from "lucide-react";

export type ConnectionStatus =
  | "checking"
  | "connected"
  | "disconnected";

interface StatusBarProps {
  connectionStatus: ConnectionStatus;
  documentCount: number;
}

const STATUS_LABELS: Record<ConnectionStatus, string> = {
  checking: "Checking backend...",
  connected: "Backend connected",
  disconnected: "Backend disconnected",
};

/**
 * Displays backend connectivity and application status.
 */
export default function StatusBar({
  connectionStatus,
  documentCount,
}: StatusBarProps) {
  return (
    <footer className="status-bar">
      <div className="status-group" role="status">
        <span
          className={`status-dot status-dot--${connectionStatus}`}
          aria-hidden="true"
        />

        <span>{STATUS_LABELS[connectionStatus]}</span>

        <span aria-hidden="true">·</span>

        <span>
          {documentCount}{" "}
          {documentCount === 1 ? "document" : "documents"}
        </span>
      </div>

      <div className="status-group">
        <ShieldCheck size={12} aria-hidden="true" />
        <span>EvidenceGuard v0.1.0</span>
      </div>
    </footer>
  );
}
