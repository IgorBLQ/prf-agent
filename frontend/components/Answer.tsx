import type { ChatResponse, Status } from "@/lib/types";
import { Trace } from "./Trace";

export const STATUS: Record<Status, string> = {
  approved: "Conferida pelo revisor",
  rejected: "Recusada pelo revisor",
  step_limit: "Sem resposta no limite de passos",
  model_error: "Erro do modelo",
};

function plural(count: number, one: string, many: string): string {
  return `${count} ${count === 1 ? one : many}`;
}

export function Answer({ result }: { result: ChatResponse }) {
  const tools = result.trace.filter((step) => step.kind === "tool" && step.role === "analyst");
  return (
    <article className={`answer answer-${result.status}`}>
      <p className="badge">{STATUS[result.status]}</p>
      {result.answer ? <p className="answer-text">{result.answer}</p> : null}
      {result.error ? <p className="answer-error">{result.error}</p> : null}
      {result.review && result.review.checked.length > 0 ? (
        <p className="review">
          Números conferidos: {result.review.checked.join(", ")}
          {result.attempts > 1 ? ` (na tentativa ${result.attempts})` : ""}
        </p>
      ) : null}
      <details className="details">
        <summary>
          Rastro: {plural(result.trace.length, "passo", "passos")},{" "}
          {plural(tools.length, "chamada de ferramenta", "chamadas de ferramenta")}
        </summary>
        {result.plan.length > 0 ? (
          <div className="plan">
            <h3>Plano</h3>
            <ol>
              {result.plan.map((step, index) => (
                // biome-ignore lint/suspicious/noArrayIndexKey: a plan never changes or reorders
                <li key={index}>{step}</li>
              ))}
            </ol>
          </div>
        ) : null}
        <Trace steps={result.trace} />
      </details>
    </article>
  );
}
