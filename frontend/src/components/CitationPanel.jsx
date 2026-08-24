import { BookOpen } from "lucide-react";
import MetricBadge from "./MetricBadge";

export default function CitationPanel({ citations }) {
  if (!citations || citations.length === 0) return null;

  return (
    <div className="mt-2 space-y-2">
      {citations.map((citation) => (
        <div key={citation.chunk_id} className="rounded-xl border border-hairline bg-surface-page p-3">
          <div className="mb-2 flex flex-wrap items-center gap-1.5">
            {typeof citation.similarity === "number" ? (
              <MetricBadge>Vector Similarity: {citation.similarity}%</MetricBadge>
            ) : (
              <MetricBadge tone="muted">Pinned Context</MetricBadge>
            )}
            {citation.embedding_model && (
              <MetricBadge tone="muted">Embedding: {citation.embedding_model}</MetricBadge>
            )}
            {citation.source && <MetricBadge tone="muted">Source: {citation.source}</MetricBadge>}
          </div>

          <div className="mb-1.5 flex items-center gap-2">
            <BookOpen size={13} className="shrink-0 text-cyan-600" />
            <span className="text-xs font-medium text-ink-secondary">{citation.category}</span>
            <span className="ml-auto font-mono text-[10px] text-ink-muted">{citation.chunk_id}</span>
          </div>
          <p className="text-sm leading-relaxed text-ink-primary">{citation.text}</p>
        </div>
      ))}
    </div>
  );
}
