import { GraduationCap, User } from "lucide-react";
import CitationPanel from "./CitationPanel";

export default function ChatMessage({ role, content, citations }) {
  const isUser = role === "user";

  return (
    <div className={`flex gap-3 ${isUser ? "flex-row-reverse" : ""}`}>
      <div
        className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${
          isUser ? "bg-brand-450 text-white" : "bg-brand-100 text-brand-650"
        }`}
      >
        {isUser ? <User size={16} /> : <GraduationCap size={16} />}
      </div>
      <div className={`flex max-w-[80%] flex-col ${isUser ? "items-end" : "items-start"}`}>
        <div
          className={`whitespace-pre-wrap rounded-2xl px-4 py-2.5 text-sm leading-relaxed shadow-sm ${
            isUser
              ? "rounded-tr-sm bg-brand-450 text-white"
              : "rounded-tl-sm border border-hairline border-l-2 border-l-brand-350 bg-surface/85 text-ink-primary backdrop-blur-md"
          }`}
        >
          {content}
        </div>
        {!isUser && citations && citations.length > 0 && (
          <div className="w-full max-w-xl">
            <CitationPanel citations={citations} />
          </div>
        )}
      </div>
    </div>
  );
}
