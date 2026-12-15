import type { ChatResponse, Step } from "@/lib/types";

const step: Step = {
  index: 1,
  role: "planner",
  kind: "model",
  duration_ms: 0,
  content: "",
  tool_calls: [],
  tool: null,
  arguments: {},
  result_chars: 0,
  error: null,
};

export function makeStep(changes: Partial<Step> = {}): Step {
  return { ...step, ...changes };
}

const query = {
  kind: "tool",
  tool: "query",
  arguments: { years: [2019] },
  result_chars: 157,
} as const;

/** What the API answers with `LLM=fake` and the test data. */
export const approved: ChatResponse = {
  status: "approved",
  answer: "The PRF recorded 300 accidents on federal highways in 2019.",
  plan: ["query years=[2019]", "answer with the total"],
  attempts: 1,
  error: null,
  review: { approved: true, checked: ["300", "2019"], unmatched: [], reason: "" },
  trace: [
    makeStep({ content: "1. query years=[2019]\n2. answer with the total" }),
    makeStep({ index: 2, role: "analyst", tool_calls: ["query"] }),
    makeStep({ index: 3, role: "analyst", ...query }),
    makeStep({ index: 4, role: "analyst", content: "The PRF recorded 300 accidents." }),
    makeStep({ index: 5, role: "reviewer", ...query }),
    makeStep({
      index: 6,
      role: "reviewer",
      kind: "review",
      content: "approved: 2 numbers checked",
    }),
  ],
};

export const rejected: ChatResponse = {
  ...approved,
  status: "rejected",
  answer: "There were 302 accidents.",
  attempts: 2,
  error: "numbers not found in the tool results: 302",
  review: {
    approved: false,
    checked: ["302"],
    unmatched: ["302"],
    reason: "numbers not found in the tool results: 302",
  },
};

export const modelError: ChatResponse = {
  status: "model_error",
  answer: "",
  plan: [],
  attempts: 1,
  error: "cannot reach Ollama: connection refused",
  review: null,
  trace: [makeStep({ error: "cannot reach Ollama: connection refused" })],
};
