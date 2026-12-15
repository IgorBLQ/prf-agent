import type { ChatResponse } from "./types";

/** An error to show the user, in their words rather than in HTTP terms. */
export class AskError extends Error {}

export async function ask(question: string, signal?: AbortSignal): Promise<ChatResponse> {
  let response: Response;
  try {
    response = await fetch("/api/chat", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ question }),
      signal,
    });
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") throw error;
    throw new AskError("Não foi possível falar com o servidor. Confira se ele está rodando.");
  }
  if (response.status === 422) {
    throw new AskError("A pergunta precisa ter entre 1 e 500 caracteres.");
  }
  if (response.status === 502 || response.status === 504) {
    throw new AskError("A API do agente não respondeu. Confira se o backend está no ar.");
  }
  if (!response.ok) {
    throw new AskError(`O servidor respondeu com erro ${response.status}.`);
  }
  return (await response.json()) as ChatResponse;
}
