"use client";

import { type FormEvent, useEffect, useRef, useState } from "react";

import { type Conversation, EMPTY, readEvents, receive } from "@/lib/ask";

import { Answer } from "./answer";
import { Sources } from "./sources";

export function Ask({ examples }: { examples: string[] }) {
  const [draft, setDraft] = useState("");
  const [state, setState] = useState<Conversation>(EMPTY);
  const [active, setActive] = useState<number | null>(null);
  const request = useRef<AbortController | null>(null);
  const busy = state.status === "searching" || state.status === "answering";

  useEffect(() => () => request.current?.abort(), []);

  async function ask(question: string) {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    // A newer question replaces this one, so late events from this one are dropped.
    const update = (change: (state: Conversation) => Conversation) => {
      if (request.current === controller) setState(change);
    };

    setDraft(question);
    setActive(null);
    setState({ ...EMPTY, status: "searching", question });
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question }),
        signal: controller.signal,
      });
      if (!response.ok || !response.body) {
        const { message } = await response.json();
        update((s) => ({ ...s, status: "failed", notice: message }));
        return;
      }
      for await (const event of readEvents(response.body)) update((s) => receive(s, event));
      update((s) =>
        s.status === "answering"
          ? { ...s, status: "failed", notice: "The connection closed before the answer finished." }
          : s,
      );
    } catch {
      update((s) =>
        controller.signal.aborted
          ? { ...s, status: "stopped", notice: "Stopped." }
          : { ...s, status: "failed", notice: "The connection was lost. Try again." },
      );
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault();
    const question = draft.trim();
    if (question && !busy) void ask(question);
  }

  function openSource(number: number) {
    setActive(number);
    const behavior = matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth";
    const card = document.getElementById(`source-${number}`);
    card?.scrollIntoView({ block: "nearest", behavior });
    card?.focus({ preventScroll: true });
  }

  return (
    <>
      <form onSubmit={submit} className="ask">
        <label htmlFor="question">Your question</label>
        <div className="ask-row">
          <input
            id="question"
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            maxLength={2000}
            autoComplete="off"
            autoFocus
          />
          {/* The keys keep these two apart. As one element, Stop turns into the submit button during
              its own click, and the browser then asks the question again. */}
          {busy ? (
            <button key="stop" type="button" onClick={() => request.current?.abort()}>
              Stop
            </button>
          ) : (
            <button key="ask" type="submit" disabled={!draft.trim()}>
              Ask
            </button>
          )}
        </div>
      </form>

      {state.status === "idle" ? (
        <ul className="examples" aria-label="Example questions">
          {examples.map((example) => (
            <li key={example}>
              <button type="button" onClick={() => void ask(example)}>
                {example}
              </button>
            </li>
          ))}
        </ul>
      ) : (
        <div className="result">
          <Answer state={state} onCite={openSource} />
          <Sources state={state} active={active} />
        </div>
      )}
    </>
  );
}
