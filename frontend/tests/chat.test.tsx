import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { Chat } from "@/components/Chat";
import { EXAMPLES } from "@/components/Examples";
import { approved } from "./fixtures";

const fetch = vi.fn();

/** A backend that never answers, and fails the way the browser does when cancelled. */
function pending(_url: string, init: RequestInit): Promise<Response> {
  return new Promise((_resolve, reject) => {
    init.signal?.addEventListener("abort", () =>
      reject(new DOMException("cancelled", "AbortError")),
    );
  });
}

beforeEach(() => {
  fetch.mockReset();
  vi.stubGlobal("fetch", fetch);
});

describe("Chat", () => {
  it("answers a typed question and clears the field", async () => {
    fetch.mockResolvedValue(Response.json(approved));
    render(<Chat />);

    await userEvent.type(screen.getByLabelText("Sua pergunta"), "  Quantos acidentes?  {Enter}");

    expect(await screen.findByText(approved.answer)).toBeVisible();
    expect(screen.getByText("Quantos acidentes?")).toBeVisible();
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ question: "Quantos acidentes?" });
    expect(screen.getByLabelText("Sua pergunta")).toHaveValue("");
  });

  it("asks an example question on click, then hides the examples", async () => {
    fetch.mockResolvedValue(Response.json(approved));
    render(<Chat />);

    await userEvent.click(screen.getByRole("button", { name: EXAMPLES[1] }));

    expect(await screen.findByText(approved.answer)).toBeVisible();
    expect(JSON.parse(fetch.mock.calls[0][1].body)).toEqual({ question: EXAMPLES[1] });
    expect(screen.queryByRole("button", { name: EXAMPLES[0] })).toBeNull();
  });

  it("does not send an empty question", async () => {
    render(<Chat />);

    await userEvent.type(screen.getByLabelText("Sua pergunta"), "   {Enter}");

    expect(screen.getByRole("button", { name: "Perguntar" })).toBeDisabled();
    expect(fetch).not.toHaveBeenCalled();
  });

  it("blocks new questions while it waits, and can cancel", async () => {
    fetch.mockImplementation(pending);
    render(<Chat />);
    await userEvent.click(screen.getByRole("button", { name: EXAMPLES[0] }));

    expect(screen.getByRole("status")).toHaveTextContent("Pensando… 0 s");
    expect(screen.getByLabelText("Sua pergunta")).toBeDisabled();

    await userEvent.click(screen.getByRole("button", { name: "Cancelar" }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Pergunta cancelada.");
    expect(screen.getByLabelText("Sua pergunta")).toBeEnabled();
  });

  it("counts the seconds of the wait", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      fetch.mockImplementation(pending);
      render(<Chat />);
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      await user.click(screen.getByRole("button", { name: EXAMPLES[0] }));

      act(() => vi.advanceTimersByTime(3000));

      expect(screen.getByRole("status")).toHaveTextContent("Pensando… 3 s");
    } finally {
      vi.useRealTimers();
    }
  });

  it("shows an error and answers on the retry", async () => {
    fetch.mockResolvedValueOnce(new Response("{}", { status: 502 }));
    fetch.mockResolvedValueOnce(Response.json(approved));
    render(<Chat />);
    await userEvent.click(screen.getByRole("button", { name: EXAMPLES[0] }));
    expect(await screen.findByRole("alert")).toHaveTextContent("A API do agente não respondeu");

    await userEvent.click(screen.getByRole("button", { name: "Tentar de novo" }));

    expect(await screen.findByText(approved.answer)).toBeVisible();
    expect(fetch).toHaveBeenCalledTimes(2);
  });

  it("survives a reply that is not JSON", async () => {
    fetch.mockResolvedValue(new Response("<html>"));
    render(<Chat />);

    await userEvent.click(screen.getByRole("button", { name: EXAMPLES[0] }));

    expect(await screen.findByRole("alert")).toHaveTextContent("Algo deu errado.");
  });
});
