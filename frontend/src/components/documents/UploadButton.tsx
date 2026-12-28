
import { useRef } from "react";
import type { ChangeEvent } from "react";

import { Upload, LoaderCircle } from "lucide-react";

const MAX_FILE_SIZE = 20 * 1024 * 1024;

interface UploadButtonProps {
  isUploading: boolean;
  disabled?: boolean;
  onUpload: (file: File) => void;
  onError: (message: string) => void;
}

/**
 * Provides PDF selection and client-side file validation.
 */
export default function UploadButton({
  isUploading,
  disabled = false,
  onUpload,
  onError,
}: UploadButtonProps) {
  const inputRef = useRef<HTMLInputElement>(null);

  function handleFileChange(
    event: ChangeEvent<HTMLInputElement>,
  ) {
    const file = event.target.files?.[0];

    // Allow the same file to be selected again.
    event.target.value = "";

    if (!file || disabled || isUploading) {
      return;
    }

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      onError("Only PDF files are supported.");
      return;
    }

    if (file.size === 0) {
      onError("The selected file is empty.");
      return;
    }

    if (file.size > MAX_FILE_SIZE) {
      onError("The PDF file must not exceed 20 MB.");
      return;
    }

    onUpload(file);
  }

  return (
    <div className="upload-control">
      <input
        ref={inputRef}
        type="file"
        accept=".pdf,application/pdf"
        hidden
        disabled={disabled || isUploading}
        onChange={handleFileChange}
      />

      <button
        type="button"
        className="button button--primary button--full"
        disabled={disabled || isUploading}
        aria-busy={isUploading}
        onClick={() => inputRef.current?.click()}
      >
        {isUploading ? (
          <>
            <LoaderCircle
              size={17}
              className="spinner-icon upload-spinner"
              aria-hidden="true"
            />
            Processing PDF...
          </>
        ) : (
          <>
            <Upload size={17} aria-hidden="true" />
            Upload PDF
          </>
        )}
      </button>

      <p className="upload-hint">
        {isUploading
          ? "Parsing, analysing and indexing your document."
          : "PDF files up to 20 MB"}
      </p>
    </div>
  );
}
