import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import { Answer } from "@/components/Answer";
import { approved, modelError, rejected } from "./fixtures";

describe("Answer", () => {
  it("shows an approved answer and the numbers that were checked", () => {
    render(<Answer result={approved} />);

    expect(screen.getByText("Conferida pelo revisor")).toBeVisible();
    expect(screen.getByText(approved.answer)).toBeVisible();
    expect(screen.getByText("Números conferidos: 300, 2019")).toBeVisible();
  });

  it("opens the trace with the plan", async () => {
    render(<Answer result={approved} />);
    const plan = screen.getByText("answer with the total");
    expect(plan).not.toBeVisible();

    await userEvent.click(screen.getByText("Rastro: 6 passos, 1 chamada de ferramenta"));

    expect(plan).toBeVisible();
  });

  it("says why an answer was rejected and on which attempt", () => {
    render(<Answer result={rejected} />);

    expect(screen.getByText("Recusada pelo revisor")).toBeVisible();
    expect(screen.getByText("numbers not found in the tool results: 302")).toBeVisible();
    expect(screen.getByText(/na tentativa 2/)).toBeVisible();
  });

  it("shows a model error without an answer, a review or a plan", () => {
    render(<Answer result={modelError} />);

    expect(screen.getByText("Erro do modelo")).toBeVisible();
    expect(screen.getAllByText("cannot reach Ollama: connection refused")[0]).toBeVisible();
    expect(screen.queryByText(/Números conferidos/)).toBeNull();
    expect(screen.queryByText("Plano")).toBeNull();
    expect(screen.getByText("Rastro: 1 passo, 0 chamadas de ferramenta")).toBeVisible();
  });
});
