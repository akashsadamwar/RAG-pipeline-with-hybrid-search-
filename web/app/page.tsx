import { Ask } from "./ask";

// Change these with your documents.
const EXAMPLES = [
  "How many weeks of parental leave do US team members get?",
  "What is the RRSP employer match in Canada?",
  "What must never be written to security logs?",
];

export default function Page() {
  return (
    <main>
      <h1>Ask the handbook</h1>
      <Ask examples={EXAMPLES} />
    </main>
  );
}
