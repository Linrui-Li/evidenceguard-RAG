
import { AlertCircle, X } from "lucide-react";

interface ErrorMessageProps {
  message: string;
  onDismiss?: () => void;
}

/**
 * Reusable error notification.
 */
export default function ErrorMessage({
  message,
  onDismiss,
}: ErrorMessageProps) {
  return (
    <div className="error-message" role="alert">
      <AlertCircle size={18} aria-hidden="true" />

      <div className="error-message__content">
        {message}
      </div>

      {onDismiss && (
        <button
          type="button"
          className="icon-button error-message__dismiss"
          onClick={onDismiss}
          aria-label="Dismiss error"
        >
          <X size={16} aria-hidden="true" />
        </button>
      )}
    </div>
  );
}
