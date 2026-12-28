
import { ShieldCheck, Database } from "lucide-react";

/**
 * Main application header.
 */
export default function Header() {
  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-icon">
          <ShieldCheck size={25} aria-hidden="true" />
        </div>

        <div>
          <h1 className="brand-name">
            EvidenceGuard
          </h1>

          <p className="brand-description">
            Evidence-grounded document intelligence
          </p>
        </div>
      </div>

      <div className="header-badge">
        <Database size={14} aria-hidden="true" />
        <span>Multimodal RAG</span>
      </div>
    </header>
  );
}
