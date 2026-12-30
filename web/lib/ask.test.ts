import assert from "node:assert/strict";
import { test } from "node:test";

import { type AskEvent, type Conversation, EMPTY, readEvents, receive } from "./ask.ts";

const run = (...events: AskEvent[]): Conversation => events.reduce(receive, EMPTY);
const text = (value: string): AskEvent => ({ type: "text", text: value });
const cite = (chunk_id: number, quote = "q"): AskEvent => ({ type: "citation", chunk_id, quote });

test("citations are numbered by first use and reused", () => {
  const state = run(text("A."), cite(70), text(" B."), cite(12), text(" C."), cite(70, "other"));
  assert.equal(state.answer, "A.[1](#source-1) B.[2](#source-2) C.[1](#source-1)");
  assert.deepEqual(state.cited, [
    { chunkId: 70, quotes: ["q", "other"] },
    { chunkId: 12, quotes: ["q"] },
  ]);
});

test("two quotes from one chunk behind the same text show one marker", () => {
  const state = run(text("A."), cite(1, "x"), cite(2), cite(1, "y"));
  assert.equal(state.answer, "A.[1](#source-1)[2](#source-2)");
});

test("a marker stays on the line of the text it supports", () => {
  assert.equal(run(text("- one\n- two\n\n"), cite(1)).answer, "- one\n- two[1](#source-1)\n\n");
});

test("events survive any split of the byte stream", async () => {
  const events = [text("Café ✓\n\nnext"), cite(3), { type: "done", stop_reason: "end_turn" }];
  const bytes = new TextEncoder().encode(
    events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join(""),
  );
  for (const size of [1, 2, 7, bytes.length]) {
    const body = new ReadableStream<Uint8Array<ArrayBuffer>>({
      start(controller) {
        for (let i = 0; i < bytes.length; i += size) controller.enqueue(bytes.slice(i, i + size));
        controller.close();
      },
    });
    const seen = [];
    for await (const event of readEvents(body)) seen.push(event);
    assert.deepEqual(seen, events);
  }
});
