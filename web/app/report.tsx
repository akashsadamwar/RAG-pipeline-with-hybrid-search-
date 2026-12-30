"use client";

import { type FormEvent, useState } from "react";

import { type Conversation, plainAnswer } from "@/lib/ask";

export function Report({ state }: { state: Conversation }) {
  const [step, setStep] = useState<"closed" | "open" | "sending" | "sent">("closed");
  const [comment, setComment] = useState("");
  const [problem, setProblem] = useState("");

  async function send(event: FormEvent) {
    event.preventDefault();
    setStep("sending");
    setProblem("");
    try {
      const response = await fetch("/api/reports", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ question: state.question, answer: plainAnswer(state), comment }),
      });
      if (!response.ok) throw new Error((await response.json()).message);
      setStep("sent");
    } catch (error) {
      setProblem(error instanceof Error ? error.message : "The report was not saved.");
      setStep("open");
    }
  }

  if (step === "sent") {
    return (
      <p role="status" className="notice">
        Reported. This question can now be added to the golden set.
      </p>
    );
  }
  if (step === "closed") {
    return (
      <button type="button" className="quiet-button" onClick={() => setStep("open")}>
        Report a wrong answer
      </button>
    );
  }
  return (
    <form className="report" onSubmit={send}>
      <label htmlFor="comment">What is wrong with this answer? (optional)</label>
      <textarea
        id="comment"
        rows={3}
        maxLength={2000}
        value={comment}
        onChange={(e) => setComment(e.target.value)}
        autoFocus
      />
      <p className="notice">Your question and this answer are saved with the report.</p>
      {problem && (
        <p role="alert" className="notice failed">
          {problem}
        </p>
      )}
      <button type="submit" disabled={step === "sending"}>
        Send report
      </button>
      <button type="button" className="quiet-button" onClick={() => setStep("closed")}>
        Cancel
      </button>
    </form>
  );
}
