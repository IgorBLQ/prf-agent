import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { describe as describeStep, Trace } from "@/components/Trace";
import { approved, makeStep } from "./fixtures";

describe("Trace", () => {
  it("lists every step in order with its role", () => {
    render(<Trace steps={approved.trace} />);

    const roles = screen.getAllByRole("listitem").map((item) => item.children[1].textContent);
    expect(roles).toEqual(["Planejador", "Analista", "Analista", "Analista", "Revisor", "Revisor"]);
  });

  it("shows the error of a step", () => {
    render(<Trace steps={[makeStep({ kind: "tool", tool: "forecast", error: "unknown tool" })]} />);

    const item = screen.getByRole("listitem");
    expect(within(item).getByText("unknown tool")).toBeVisible();
    expect(item).toHaveClass("step-error");
  });

  it("shows a role it does not know as it came", () => {
    render(<Trace steps={[makeStep({ role: "critic" })]} />);

    expect(screen.getByText("critic")).toBeVisible();
  });
});

describe("what a step did", () => {
  it.each([
    [approved.trace[1], "pediu query"],
    [approved.trace[2], 'query({"years":[2019]}) → 157 caracteres'],
    [approved.trace[3], "The PRF recorded 300 accidents."],
    [approved.trace[5], "approved: 2 numbers checked"],
    [makeStep(), "(resposta vazia)"],
  ])("step %#", (step, text) => {
    expect(describeStep(step)).toBe(text);
  });
});
