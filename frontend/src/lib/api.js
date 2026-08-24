const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

export class ChatApiError extends Error {}

export async function sendChatMessage(message, history = []) {
  let response;
  try {
    response = await fetch(`${API_BASE_URL}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message,
        history: history.map(({ role, content }) => ({ role, content })),
      }),
    });
  } catch {
    throw new ChatApiError(
      `백엔드 서버(${API_BASE_URL})에 연결할 수 없습니다. uvicorn 서버가 실행 중인지 확인하세요.`,
    );
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const detail = body?.detail ? JSON.stringify(body.detail) : response.statusText;
    throw new ChatApiError(`서버 오류 (${response.status}): ${detail}`);
  }

  return response.json();
}
