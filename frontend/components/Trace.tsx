import type { Step } from "@/lib/types";

const ROLES: Record<string, string> = {
  planner: "Planejador",
  analyst: "Analista",
  reviewer: "Revisor",
};

const KINDS: Record<Step["kind"], string> = {
  model: "modelo",
  tool: "ferramenta",
  review: "revisão",
};

/** What a step did, in one line. */
export function describe(step: Step): string {
  if (step.kind === "tool") {
    return `${step.tool}(${JSON.stringify(step.arguments)}) → ${step.result_chars} caracteres`;
  }
  if (step.kind === "review") return step.content;
  if (step.tool_calls.length > 0) return `pediu ${step.tool_calls.join(", ")}`;
  return step.content || "(resposta vazia)";
}

export function Trace({ steps }: { steps: Step[] }) {
  return (
    <ol className="trace">
      {steps.map((step) => (
        <li key={step.index} className={`step step-${step.kind}${step.error ? " step-error" : ""}`}>
          <span className="step-index">{step.index}</span>
          <span className="step-role">{ROLES[step.role] ?? step.role}</span>
          <span className="step-kind">{KINDS[step.kind]}</span>
          <span className="step-what">
            {describe(step)}
            {step.error && <span className="step-error-text">{step.error}</span>}
          </span>
          <span className="step-time">{Math.round(step.duration_ms)} ms</span>
        </li>
      ))}
    </ol>
  );
}
