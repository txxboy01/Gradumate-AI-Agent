import { useEffect, useRef, useState } from "react";
import { AlertCircle, GraduationCap, Loader2, Send } from "lucide-react";
import ChatMessage from "./components/ChatMessage";
import QuickTags from "./components/QuickTags";
import { ChatApiError, sendChatMessage } from "./lib/api";

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;

    const history = messages;
    setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    setInput("");
    setLoading(true);
    setError(null);

    try {
      const data = await sendChatMessage(trimmed, history);
      setMessages((prev) => [
        ...prev,
        { role: "assistant", content: data.answer, citations: data.citations },
      ]);
    } catch (err) {
      setError(err instanceof ChatApiError ? err.message : "알 수 없는 오류가 발생했습니다.");
    } finally {
      setLoading(false);
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    sendMessage(input);
  }

  function handleKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage(input);
    }
  }

  return (
    <div className="flex h-screen flex-col bg-surface-page">
      <header className="shrink-0 border-b border-hairline bg-surface/85 px-6 py-4 backdrop-blur-md">
        <div className="mx-auto flex max-w-3xl items-baseline gap-3">
          <h1 className="text-xl font-extrabold tracking-tight text-ink-primary">GraduMate</h1>
          <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-cyan-600">SCNU</span>
          <span className="hidden text-sm text-ink-secondary sm:inline">교육과정 편람 기반 순천대 AI 에이전트</span>
        </div>
      </header>

      <div className="shrink-0 border-b border-hairline bg-surface/85 px-6 py-4 backdrop-blur-md">
        <div className="mx-auto max-w-3xl">
          <QuickTags onSelect={sendMessage} disabled={loading} />
        </div>
      </div>

      <main className="flex-1 overflow-y-auto px-6 py-6">
        <div className="mx-auto flex max-w-3xl flex-col gap-5">
          {messages.length === 0 && (
            <div className="flex flex-col items-center justify-center gap-3 py-16 text-center">
              <GraduationCap size={32} className="text-brand-450" />
              <p className="text-sm text-ink-muted">
                2023학년도 순천대학교 교육과정 편람에 대해 무엇이든 물어보세요.
                <br />
                인공지능공학부·전기공학과·전자공학과 학사규정을 답변할 수 있어요.
              </p>
            </div>
          )}

          {messages.map((message, index) => (
            <ChatMessage
              key={index}
              role={message.role}
              content={message.content}
              citations={message.citations}
            />
          ))}

          {loading && (
            <div className="flex items-center gap-2 pl-11 text-sm text-ink-muted">
              <Loader2 size={16} className="animate-spin text-brand-450" />
              답변 생성 중...
            </div>
          )}

          {error && (
            <div className="flex items-start gap-2 rounded-xl border border-status-critical/30 bg-status-critical/10 p-3">
              <AlertCircle size={16} className="mt-0.5 shrink-0 text-status-critical" />
              <p className="text-sm text-ink-primary">{error}</p>
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </main>

      <form onSubmit={handleSubmit} className="shrink-0 border-t border-hairline bg-surface/85 px-6 py-4 backdrop-blur-md">
        <div className="mx-auto flex max-w-3xl items-end gap-2">
          <textarea
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={handleKeyDown}
            disabled={loading}
            placeholder="학사규정에 대해 질문해보세요... (Shift+Enter로 줄바꿈)"
            rows={1}
            className="max-h-32 flex-1 resize-none rounded-xl border border-hairline bg-surface-page px-4 py-2.5 text-sm text-ink-primary placeholder:text-ink-muted focus:outline-none focus:ring-2 focus:ring-brand-350 disabled:opacity-60"
          />
          <button
            type="submit"
            disabled={loading || !input.trim()}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-brand-450 text-white transition-colors hover:bg-brand-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? <Loader2 size={16} className="animate-spin" /> : <Send size={16} />}
          </button>
        </div>
      </form>
    </div>
  );
}
