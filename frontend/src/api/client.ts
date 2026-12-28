
/**
 * Shared HTTP client for the EvidenceGuard backend.
 */

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

const DEFAULT_TIMEOUT_MS = 30_000;

interface RequestOptions extends RequestInit {
  timeoutMs?: number;
}

/**
 * Represents an HTTP error returned by the backend.
 */
export class ApiError extends Error {
  readonly status: number;
  readonly details: unknown;

  constructor(
    message: string,
    status: number,
    details: unknown = null,
  ) {
    super(message);

    this.name = "ApiError";
    this.status = status;
    this.details = details;
  }
}

/**
 * Checks whether a value is a non-null object.
 */
function isRecord(
  value: unknown,
): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

/**
 * Extracts a readable message from a backend error response.
 */
function extractErrorMessage(
  payload: unknown,
  fallback: string,
): string {
  if (!isRecord(payload)) {
    return typeof payload === "string" && payload.trim()
      ? payload
      : fallback;
  }

  const detail = payload.detail;

  if (typeof detail === "string") {
    return detail;
  }

  if (
    isRecord(detail) &&
    typeof detail.message === "string"
  ) {
    return detail.message;
  }

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item: unknown) =>
        isRecord(item) && typeof item.msg === "string"
          ? item.msg
          : "",
      )
      .filter(Boolean);

    if (messages.length > 0) {
      return messages.join("; ");
    }
  }

  if (typeof payload.answer === "string") {
    return payload.answer;
  }

  if (typeof payload.message === "string") {
    return payload.message;
  }

  return fallback;
}

/**
 * Reads JSON or plain-text response content.
 */
async function readResponse(
  response: Response,
): Promise<unknown> {
  const text = await response.text();

  if (!text.trim()) {
    return null;
  }

  try {
    return JSON.parse(text) as unknown;
  } catch {
    return text;
  }
}

/**
 * Sends an HTTP request with timeout and error handling.
 */
export async function apiRequest<T>(
  path: string,
  options: RequestOptions = {},
): Promise<T> {
  const {
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal: externalSignal,
    ...requestOptions
  } = options;

  const controller = new AbortController();

  let timedOut = false;

  const timeoutId = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const abortRequest = () => controller.abort();

  if (externalSignal?.aborted) {
    controller.abort();
  } else {
    externalSignal?.addEventListener(
      "abort",
      abortRequest,
      { once: true },
    );
  }

  try {
    const headers = new Headers(requestOptions.headers);

    headers.set("Accept", "application/json");

    if (
      requestOptions.body != null &&
      typeof requestOptions.body === "string" &&
      !headers.has("Content-Type")
    ) {
      headers.set("Content-Type", "application/json");
    }

    const response = await fetch(
      `${API_BASE_URL}${path}`,
      {
        ...requestOptions,
        headers,
        signal: controller.signal,
      },
    );

    const payload = await readResponse(response);

    if (!response.ok) {
      throw new ApiError(
        extractErrorMessage(
          payload,
          `Request failed (${response.status}).`,
        ),
        response.status,
        payload,
      );
    }

    if (
      payload === null ||
      typeof payload !== "object"
    ) {
      throw new ApiError(
        "The server returned an invalid response.",
        response.status,
        payload,
      );
    }

    return payload as T;
  } catch (error: unknown) {
    if (error instanceof ApiError) {
      throw error;
    }

    if (timedOut) {
      throw new ApiError(
        "The request timed out. Please try again.",
        0,
      );
    }

    if (controller.signal.aborted) {
      throw new ApiError(
        "The request was cancelled.",
        0,
      );
    }

    throw new ApiError(
      "Unable to connect to the backend. Please check that the server is running.",
      0,
      error,
    );
  } finally {
    clearTimeout(timeoutId);

    externalSignal?.removeEventListener(
      "abort",
      abortRequest,
    );
  }
}

/**
 * Checks whether the backend process is reachable.
 */
export function checkHealth(
  signal?: AbortSignal,
): Promise<{ status: string }> {
  return apiRequest<{ status: string }>("/health", {
    method: "GET",
    timeoutMs: 5_000,
    signal,
  });
}
