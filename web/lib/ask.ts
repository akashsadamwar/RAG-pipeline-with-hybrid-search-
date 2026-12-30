export type Source = {
  id: number;
  source_uri: string;
  title: string;
  heading_path: string;
  content: string;
  vector_rank: number | null;
  keyword_rank: number | null;
};

export type AskEvent =
  | { type: "sources"; sources: Source[] }
  | { type: "text"; text: string }
  | { type: "citation"; chunk_id: number; quote: string }
  | { type: "done"; stop_reason: string }
  | { type: "error"; message: string };

export type Cited = { chunkId: number; quotes: string[] };

export type Conversation = {
  status: "idle" | "searching" | "answering" | "done" | "stopped" | "failed";
  question: string;
  /** Markdown. Citation n is written as the link [n](#source-n). */
  answer: string;
  sources: Source[];
  /** In order of first use, so citation n is cited[n - 1]. */
  cited: Cited[];
  notice: string;
};

export const EMPTY: Conversation = {
  status: "idle",
  question: "",
  answer: "",
  sources: [],
  cited: [],
  notice: "",
};

export function receive(state: Conversation, event: AskEvent): Conversation {
  switch (event.type) {
    case "sources":
      return { ...state, status: "answering", sources: event.sources };
    case "text":
      return { ...state, answer: state.answer + event.text };
    case "citation":
      return cite(state, event.chunk_id, event.quote);
    case "done":
      return { ...state, status: "done", notice: noticeFor(event.stop_reason) };
    case "error":
      return { ...state, status: "failed", notice: event.message };
  }
}

function cite(state: Conversation, chunkId: number, quote: string): Conversation {
  let index = state.cited.findIndex((c) => c.chunkId === chunkId);
  const cited = [...state.cited];
  const known = cited[index];
  if (!known) {
    index = cited.push({ chunkId, quotes: [quote] }) - 1;
  } else if (!known.quotes.includes(quote)) {
    cited[index] = { chunkId, quotes: [...known.quotes, quote] };
  }

  // Keep the marker on the same line as its text, or Markdown starts a new block with it.
  const text = state.answer.trimEnd();
  const space = state.answer.slice(text.length);
  const marker = `[${index + 1}](#source-${index + 1})`;
  const markers = /(?:\[\d+\]\(#source-\d+\))*$/.exec(text)?.[0] ?? "";
  if (markers.includes(marker)) return { ...state, cited };
  return { ...state, cited, answer: text + marker + space };
}

function noticeFor(stopReason: string): string {
  if (stopReason === "refusal") return "Claude declined to answer this question.";
  if (stopReason === "max_tokens") return "The answer was cut off because it got too long.";
  return "";
}

/** The answer as people read it, without the links behind its citation numbers. */
export function plainAnswer(state: Conversation): string {
  return state.answer.replace(/\[(\d+)\]\(#source-\d+\)/g, "[$1]");
}

/** Reads server-sent events, which may be split anywhere across network chunks. */
export async function* readEvents(
  body: ReadableStream<Uint8Array<ArrayBuffer>>,
): AsyncGenerator<AskEvent> {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      buffer += value;
      const messages = buffer.split("\n\n");
      buffer = messages.pop() ?? "";
      for (const message of messages) {
        if (message.startsWith("data: ")) yield JSON.parse(message.slice(6)) as AskEvent;
      }
    }
  } finally {
    await reader.cancel().catch(() => {});
  }
}
