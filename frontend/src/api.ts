// Calls to the MedExtract API. The base URL comes from VITE_API_URL
// (default: the local backend on port 8000).

import type { ExtractRequest, RichResponse } from "./types";

const API_URL =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ||
  "http://127.0.0.1:8000";

// An API failure: HTTP status (0 = backend unreachable) and the error details
// the backend sent, e.g. the validation errors behind a 422.
export class ApiError extends Error {
  status: number;
  details?: string[];
  constructor(message: string, status: number, details?: string[]) {
    super(message);
    this.status = status;
    this.details = details;
  }
}

// POST a note and return the parsed JSON; every failure becomes an ApiError.
async function postExtract<T>(path: string, req: ExtractRequest): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(req),
    });
  } catch {
    throw new ApiError(
      `Cannot reach the API at ${API_URL}. Is the backend running ` +
        `(uvicorn medextract.api:app --reload)?`,
      0
    );
  }

  if (!res.ok) {
    let detail: unknown;
    try {
      detail = (await res.json()).detail;
    } catch {
      detail = undefined;
    }
    if (detail && typeof detail === "object" && "error" in detail) {
      const d = detail as { error: string; details?: string[] };
      throw new ApiError(d.error, res.status, d.details);
    }
    throw new ApiError(
      typeof detail === "string" ? detail : `Request failed (${res.status})`,
      res.status
    );
  }

  return (await res.json()) as T;
}

// Rich model with validated evidence + status + ICD-10 resolution paths (UI).
export function extractRich(req: ExtractRequest): Promise<RichResponse> {
  return postExtract<RichResponse>("/extract/rich", req);
}

// GET /health: model, modes and the safety disclaimer shown in the UI.
export async function health(): Promise<Record<string, unknown>> {
  const res = await fetch(`${API_URL}/health`);
  if (!res.ok) throw new ApiError("health check failed", res.status);
  return res.json();
}

export { API_URL };
