"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";
import { AskError, ask } from "@/lib/api";
import type { ChatResponse } from "@/lib/types";
import { Answer } from "./Answer";
import { Examples } from "./Examples";

interface Turn {
  id: number;
  question: string;
  result?: ChatResponse;
  error?: string;
}

export function Chat() {
  const [turns, setTurns] = useState<Turn[]>([]);
  const [question, setQuestion] = useState("");
  const [busy, setBusy] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const nextId = useRef(1);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!busy) return;
    setSeconds(0);
    const timer = setInterval(() => setSeconds((value) => value + 1), 1000);
    return () => clearInterval(timer);
  }, [busy]);

  async function send(text: string) {
    const trimmed = text.trim();
    if (!trimmed || busy) return;
    const id = nextId.current++;
    setTurns((current) => [...current, { id, question: trimmed }]);
    setQuestion("");
    setBusy(true);
    controller.current = new AbortController();
    try {
      const result = await ask(trimmed, controller.current.signal);
      setTurns((current) => current.map((turn) => (turn.id === id ? { ...turn, result } : turn)));
    } catch (error) {
      const message =
        error instanceof AskError
          ? error.message
          : error instanceof DOMException && error.name === "AbortError"
            ? "Pergunta cancelada."
            : "Algo deu errado.";
      setTurns((current) =>
        current.map((turn) => (turn.id === id ? { ...turn, error: message } : turn)),
      );
    } finally {
      setBusy(false);
      controller.current = null;
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void send(question);
  }

  return (
    <main className="chat">
      <header className="masthead">
        <h1>prf-agent</h1>
        <p>
          Pergunte sobre os acidentes nas rodovias federais. Um modelo local responde chamando
          ferramentas sobre os dados abertos da PRF, e um revisor confere cada número.
        </p>
      </header>

      {turns.length === 0 ? <Examples disabled={busy} onPick={(text) => void send(text)} /> : null}

      <section className="turns" aria-live="polite">
        {turns.map((turn) => (
          <div key={turn.id} className="turn">
            <p className="question">{turn.question}</p>
            {turn.result ? <Answer result={turn.result} /> : null}
            {turn.error ? (
              <p className="failure" role="alert">
                {turn.error}{" "}
                <button type="button" onClick={() => void send(turn.question)} disabled={busy}>
                  Tentar de novo
                </button>
              </p>
            ) : null}
            {!turn.result && !turn.error ? (
              <p className="thinking" role="status">
                Pensando… {seconds} s
                <button type="button" onClick={() => controller.current?.abort()}>
                  Cancelar
                </button>
              </p>
            ) : null}
          </div>
        ))}
      </section>

      <form className="ask" onSubmit={onSubmit}>
        <label htmlFor="question" className="visually-hidden">
          Sua pergunta
        </label>
        <input
          id="question"
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ex.: Quantos acidentes houve em 2019?"
          maxLength={500}
          disabled={busy}
          autoComplete="off"
        />
        <button type="submit" disabled={busy || !question.trim()}>
          Perguntar
        </button>
      </form>
    </main>
  );
}
