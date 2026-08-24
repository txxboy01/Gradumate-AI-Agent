// 요청받은 3개 질문만 노출한다. "조기졸업" 질문은 실제 편람 PDF에 해당 규정이 없는 것으로
// 확인되어 제외했다 - 나중에 관련 문서가 확보되면 추가한다.
const QUICK_QUESTIONS = [
  "교양 최대 인정 학점이 몇 점이야? (초과 이수 규정)",
  "파이썬프로그래밍 대체 인정 과목 알려줘",
  "캡스톤디자인 수강 조건과 선수과목 규정은?",
];

export default function QuickTags({ onSelect, disabled }) {
  return (
    <div>
      <p className="mb-2 font-mono text-[10px] uppercase tracking-wider text-ink-muted">빠른 질문</p>
      <div className="flex flex-wrap gap-2.5">
        {QUICK_QUESTIONS.map((question) => (
          <button
            key={question}
            type="button"
            disabled={disabled}
            onClick={() => onSelect(question)}
            className="rounded-full border border-brand-250/60 bg-brand-100/60 px-4 py-2 text-sm font-medium text-brand-650 transition-colors hover:border-brand-350 hover:bg-brand-150/70 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {question}
          </button>
        ))}
      </div>
    </div>
  );
}
