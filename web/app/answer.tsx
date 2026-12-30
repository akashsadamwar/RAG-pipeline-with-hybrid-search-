import Markdown from "react-markdown";

import type { Conversation } from "@/lib/ask";

import { Report } from "./report";

const PROGRESS = {
  searching: "Searching the documents…",
  answering: "Reading the passages…",
} as const;

export function Answer({
  state,
  onCite,
}: {
  state: Conversation;
  onCite: (number: number) => void;
}) {
  const waiting =
    (state.status === "searching" || state.status === "answering") && !state.answer
      ? PROGRESS[state.status]
      : "";
  return (
    <section className="answer" aria-label="Answer" aria-busy={state.status === "answering"}>
      <h2>{state.question}</h2>
      <Markdown
        // Text from a document could steer Claude into writing a link or image that leaks data.
        // Only our own citation links are shown as links, and images are never loaded.
        disallowedElements={["img"]}
        components={{
          a: ({ href, children }) => {
            const number = Number(/^#source-(\d+)$/.exec(href ?? "")?.[1]);
            if (!number) return <>{children}</>;
            return (
              <a
                className="marker"
                href={href}
                aria-label={`Source ${number}`}
                onClick={(event) => {
                  event.preventDefault();
                  onCite(number);
                }}
              >
                {number}
              </a>
            );
          },
        }}
      >
        {state.answer}
      </Markdown>
      <p role="status" className={state.status === "failed" ? "notice failed" : "notice"}>
        {waiting || state.notice}
      </p>
      {state.status === "done" && <Report state={state} />}
    </section>
  );
}
