// The shapes of the backend API, as in backend/tests/snapshots/openapi.json.

export type Status = "approved" | "rejected" | "step_limit" | "model_error";

export interface Step {
  index: number;
  role: string;
  kind: "model" | "tool" | "review";
  duration_ms: number;
  content: string;
  tool_calls: string[];
  tool: string | null;
  arguments: Record<string, unknown>;
  result_chars: number;
  error: string | null;
}

export interface Review {
  approved: boolean;
  checked: string[];
  unmatched: string[];
  reason: string;
}

export interface ChatResponse {
  status: Status;
  answer: string;
  plan: string[];
  attempts: number;
  error: string | null;
  review: Review | null;
  trace: Step[];
}
