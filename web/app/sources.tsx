import type { Conversation, Source } from "@/lib/ask";

export function Sources({ state, active }: { state: Conversation; active: number | null }) {
  const byId = new Map(state.sources.map((s) => [s.id, s]));
  const citedIds = new Set(state.cited.map((c) => c.chunkId));
  const others = state.sources.filter((s) => !citedIds.has(s.id));
  if (state.sources.length === 0) return null;

  return (
    <aside className="sources" aria-label="Sources">
      {state.cited.length > 0 && <h2>Sources</h2>}
      <ol>
        {state.cited.map(({ chunkId, quotes }, index) => {
          const source = byId.get(chunkId);
          if (!source) return null;
          const number = index + 1;
          return (
            <li
              key={chunkId}
              id={`source-${number}`}
              tabIndex={-1}
              className={active === number ? "source active" : "source"}
            >
              <span className="number">{number}</span>
              <div>
                <Heading source={source} />
                {quotes.map((quote) => (
                  <blockquote key={quote}>
                    <mark>{quote}</mark>
                  </blockquote>
                ))}
                <FoundBy source={source} />
              </div>
            </li>
          );
        })}
      </ol>
      {others.length > 0 && (
        <details open={state.status === "failed"}>
          <summary>
            {others.length} {others.length === 1 ? "passage" : "passages"} found but not cited
          </summary>
          <ul>
            {others.map((source) => (
              <li key={source.id}>
                <Heading source={source} />
                <p className="excerpt">{source.content}</p>
                <FoundBy source={source} />
              </li>
            ))}
          </ul>
        </details>
      )}
    </aside>
  );
}

function Heading({ source }: { source: Source }) {
  const section = source.heading_path.split(" > ").slice(1).join(" › ");
  const isWeb = /^https?:\/\//.test(source.source_uri);
  return (
    <h3>
      {isWeb ? (
        <a href={source.source_uri} target="_blank" rel="noreferrer">
          {source.title}
        </a>
      ) : (
        <span title={source.source_uri}>{source.title}</span>
      )}
      {section && <small>{section}</small>}
    </h3>
  );
}

function FoundBy({ source }: { source: Source }) {
  const ways = [
    source.vector_rank && `meaning, ranked ${source.vector_rank}`,
    source.keyword_rank && `keywords, ranked ${source.keyword_rank}`,
  ].filter(Boolean);
  return <p className="found-by">Found by {ways.join(" and by ")}</p>;
}
