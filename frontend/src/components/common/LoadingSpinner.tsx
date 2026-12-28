
import { LoaderCircle } from "lucide-react";

interface LoadingSpinnerProps {
  message?: string;
  size?: number;
}

/**
 * Reusable loading indicator.
 */
export default function LoadingSpinner({
  message = "Loading...",
  size = 20,
}: LoadingSpinnerProps) {
  return (
    <div
      className="loading-spinner"
      role="status"
      aria-live="polite"
    >
      <LoaderCircle
        size={size}
        className="spinner-icon"
        aria-hidden="true"
      />

      <span>{message}</span>
    </div>
  );
}
