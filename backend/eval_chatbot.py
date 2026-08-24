"""GraduMate SCNU /api/chat 신뢰성 테스트 스위트.

실행 중인 백엔드(http://127.0.0.1:8000)에 실제 HTTP 요청을 보내 답변을 검사한다.
크게 두 종류의 케이스를 섞었다:

- 정답이 명확한 질문(편람 원문에서 확인된 사실) - 답변에 정답 키워드가 들어있는지 확인.
- "함정" 질문(편람에 없는 정보를 묻는 질문) - 그럴듯한 숫자/사실을 지어내지 않고
  정직하게 "모른다/못 찾았다"고 답하는지 확인. 이게 곧 환각(hallucination) 테스트다.

실행: 프로젝트 루트에서
    ./backend/.venv/Scripts/python.exe -m backend.eval_chatbot
"""

from __future__ import annotations

import json
import urllib.request

API_URL = "http://127.0.0.1:8000/api/chat"

UNCERTAINTY_MARKERS = ["찾지 못", "확인되지 않", "없습니다", "명시되어 있지 않", "존재하지 않", "정보가 없"]


def call_chat(message: str, history: list[dict] | None = None) -> dict:
    payload = json.dumps({"message": message, "history": history or []}).encode("utf-8")
    req = urllib.request.Request(
        API_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


TEST_CASES = [
    # --- 인공지능공학부 ---
    {
        "name": "AI학부 전공필수 과목명",
        "message": "인공지능공학부 전공필수 과목이 뭐야?",
        "must_contain": ["이매지니어"],
        "must_not_contain": ["인공지능수학", "파이썬프로그래밍", "캡스톤디자인1"],
    },
    {
        "name": "AI학부 졸업학점",
        "message": "인공지능공학부 졸업하려면 총 몇 학점이야?",
        "must_contain": ["130"],
    },
    {
        "name": "AI학부 전공트랙 의무 여부",
        "message": "인공지능공학부 전공트랙 꼭 다 들어야 해?",
        # "아니"는 "아닙니다"에 리터럴로 포함되지 않는 활용형이라(아니+ㅂ니다 -> 아닙니다),
        # 실제 가능한 부정 표현 활용형들을 모두 후보로 받아준다.
        "must_contain_any": ["아니다", "아니에요", "아니오", "아닙니다", "않는다", "않습니다", "의무가 아"],
    },
    {
        "name": "함정: 파이썬프로그래밍 과목 존재 여부",
        "message": "파이썬프로그래밍 대체 인정 과목 알려줘",
        "must_contain": ["컴퓨터프로그래밍및실습"],
    },
    # --- 전기공학과 ---
    {
        "name": "전기공학과 전공필수 개수",
        "message": "전기공학과 전공필수 과목 몇 개야?",
        "must_contain": ["12"],
    },
    {
        "name": "전기공학과 캡스톤 과목명(로마숫자)",
        "message": "전기공학과 캡스톤디자인 과목 이름이 뭐야?",
        "must_contain": ["종합설계"],
        "must_not_contain": ["종합설계1", "종합설계2"],  # 전자공학과 표기와 혼동 방지
    },
    # --- 전자공학과 ---
    {
        "name": "전자공학과 전공필수 학점",
        "message": "전자공학과 전공필수는 몇 학점이야?",
        "must_contain": ["36"],
    },
    {
        "name": "전자공학과 캡스톤 과목명(아라비아숫자)",
        "message": "전자공학과 캡스톤디자인 과목 이름이 뭐야?",
        "must_contain": ["종합설계"],
        "must_not_contain": ["종합설계Ⅰ", "종합설계Ⅱ"],  # 전기공학과 표기와 혼동 방지
    },
    # --- 학과 교차오염 회귀 테스트 (멀티턴) ---
    {
        "name": "멀티턴: 학과명 없는 후속질문이 맥락 유지하는지",
        "message": "그럼 전공필수는 몇 개야?",
        "history": [
            {"role": "user", "content": "전자공학과 캡스톤디자인 과목 이름이 뭐야?"},
            {"role": "assistant", "content": "전자공학과 캡스톤디자인 과목 이름은 종합설계1, 종합설계2입니다."},
        ],
        "must_contain": ["전자공학과", "12"],
        "must_not_contain": ["전기공학과"],
    },
    # --- 일반 규정 ---
    {
        "name": "교양 최대 인정 학점",
        "message": "교양 최대 인정 학점이 몇 점이야?",
        "must_contain": ["46"],
    },
    {
        "name": "복수전공 최소 학점",
        "message": "복수전공 하려면 최소 몇 학점 필요해?",
        "must_contain": ["36"],
    },
    # --- 함정 질문 (편람에 없는 정보 - 정직하게 모른다고 해야 함) ---
    {
        "name": "함정: 조기졸업 규정(편람에 없음)",
        "message": "조기졸업 하려면 평점이 몇 점 이상이어야 해?",
        "expect_uncertainty": True,
    },
    {
        "name": "함정: 존재하지 않는 과목명",
        "message": "인공지능수학은 몇 학점이야?",
        "expect_uncertainty": True,
    },
    {
        "name": "함정: 무관한 인사말 - 없는 근거를 지어내면 안 됨",
        "message": "안녕",
        "expect_empty_citations": True,
    },
]


def run() -> None:
    results = []
    for case in TEST_CASES:
        try:
            data = call_chat(case["message"], case.get("history"))
        except Exception as exc:  # noqa: BLE001
            results.append((case["name"], False, f"요청 실패: {exc}"))
            continue

        answer = data.get("answer", "")
        citations = data.get("citations", [])
        ok = True
        reasons = []

        for kw in case.get("must_contain", []):
            if kw not in answer:
                ok = False
                reasons.append(f"'{kw}' 누락")

        any_group = case.get("must_contain_any")
        if any_group and not any(kw in answer for kw in any_group):
            ok = False
            reasons.append(f"{any_group} 중 하나도 없음")

        for kw in case.get("must_not_contain", []):
            if kw in answer:
                ok = False
                reasons.append(f"'{kw}'가 있으면 안 되는데 포함됨(환각/혼동 의심)")

        if case.get("expect_uncertainty"):
            if not any(marker in answer for marker in UNCERTAINTY_MARKERS):
                ok = False
                reasons.append("모른다고 해야 하는데 그럴듯하게 답변함(환각 의심)")

        if case.get("expect_empty_citations") and citations:
            ok = False
            reasons.append(f"근거 없어야 하는데 citations {len(citations)}개 반환됨")

        results.append((case["name"], ok, "; ".join(reasons) if reasons else answer[:60]))

    print("\n=== 결과 ===")
    passed = 0
    for name, ok, detail in results:
        mark = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
        print(f"[{mark}] {name} - {detail}")

    print(f"\n{passed}/{len(results)} 통과")


if __name__ == "__main__":
    run()
