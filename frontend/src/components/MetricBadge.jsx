export default function MetricBadge({ children, tone = "brand" }) {
  const toneClasses =
    tone === "brand"
      ? "border-brand-300/50 bg-brand-100/70 text-brand-650"
      : "border-hairline bg-surface text-ink-secondary";

  return (
    <span
      className={`inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-[10px] font-medium ${toneClasses}`}
    >
      {children}
    </span>
  );
}
