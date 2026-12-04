"use client";

import { FormEvent, useRef, useState } from "react";

type Source = { filename: string; preview: string };
type Message = {
  role: "user" | "assistant";
  content: string;
  userName?: string;
  sources?: Source[];
  fallback?: boolean;
};
type StreamEvent = {
  type: "status" | "chunk" | "sources" | "done" | "error";
  message?: string;
  content?: string;
  sources?: Source[];
  fallback?: boolean;
};

const USERS = [
  { name: "张三", department: "HR" },
  { name: "李四", department: "IT" },
  { name: "王五", department: "Finance" },
  { name: "赵六", department: "Admin" },
];
const API_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000";

export default function ChatPage() {
  const [userName, setUserName] = useState(USERS[0].name);
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [status, setStatus] = useState("");
  const [busy, setBusy] = useState(false);
  const [threadId, setThreadId] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const prompt = question.trim();
    if (!prompt || busy) return;

    const activeUserName = userName;
    const activeThreadId = threadId || crypto.randomUUID();
    setThreadId(activeThreadId);
    setQuestion("");
    setBusy(true);
    setStatus("正在检索知识库并进行 Self-RAG 反思");
    setMessages((current) => [
      ...current,
      { role: "user", content: prompt, userName: activeUserName },
      { role: "assistant", content: "" },
    ]);

    try {
      const response = await fetch(`${API_URL}/api/chat/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: prompt,
          user_name: activeUserName,
          thread_id: activeThreadId,
        }),
      });
      if (!response.ok || !response.body) {
        throw new Error(`问答服务返回错误 (${response.status})`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() ?? "";
        for (const frame of frames) {
          const dataLine = frame
            .split("\n")
            .find((line) => line.startsWith("data: "));
          if (!dataLine) continue;
          handleEvent(JSON.parse(dataLine.slice(6)) as StreamEvent);
        }
      }
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "连接服务失败，请稍后重试";
      setMessages((current) => replaceLastAssistant(current, message));
      setStatus("");
    } finally {
      setBusy(false);
      setTimeout(
        () => scrollRef.current?.scrollIntoView({ behavior: "smooth" }),
        0,
      );
    }
  }

  function handleEvent(event: StreamEvent) {
    if (event.type === "status") setStatus(event.message ?? "");
    if (event.type === "chunk") {
      setMessages((current) =>
        updateLastAssistant(current, (message) => ({
          ...message,
          content: message.content + (event.content ?? ""),
        })),
      );
    }
    if (event.type === "sources") {
      setMessages((current) =>
        updateLastAssistant(current, (message) => ({
          ...message,
          sources: event.sources ?? [],
        })),
      );
    }
    if (event.type === "done") {
      setMessages((current) =>
        updateLastAssistant(current, (message) => ({
          ...message,
          fallback: event.fallback,
        })),
      );
      setStatus("");
    }
    if (event.type === "error") {
      setMessages((current) =>
        replaceLastAssistant(
          current,
          event.message ?? "问答失败，请稍后重试",
        ),
      );
      setStatus("");
    }
  }

  function clearConversation() {
    if (busy) return;
    setMessages([]);
    setThreadId("");
    setStatus("");
  }

  return (
    <main className="min-h-screen px-4 py-8 sm:px-8">
      <div className="mx-auto flex min-h-[calc(100vh-4rem)] max-w-5xl flex-col overflow-hidden rounded-3xl bg-white shadow-xl shadow-slate-200/70">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 px-6 py-5 sm:px-9">
          <div>
            <p className="text-sm font-semibold uppercase tracking-[0.18em] text-accent">
              Enterprise knowledge
            </p>
            <h1 className="mt-1 text-2xl font-bold">企业知识库助手</h1>
          </div>
          <div className="flex items-center gap-3">
            <label htmlFor="user" className="text-sm text-slate-500">
              演示身份
            </label>
            <select
              id="user"
              value={userName}
              onChange={(event) => setUserName(event.target.value)}
              className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-sm outline-none focus:border-accent"
            >
              {USERS.map((user) => (
                <option key={user.name} value={user.name}>
                  {user.name} · {user.department}
                </option>
              ))}
            </select>
            <button
              type="button"
              onClick={clearConversation}
              disabled={busy || messages.length === 0}
              className="rounded-xl px-3 py-2 text-sm text-slate-500 hover:bg-slate-100 disabled:opacity-40"
            >
              清空对话
            </button>
          </div>
        </header>

        <section className="flex-1 space-y-6 overflow-y-auto px-5 py-8 sm:px-9">
          {messages.length === 0 ? (
            <div className="flex min-h-[52vh] flex-col items-center justify-center text-center">
              <div className="mb-5 grid h-16 w-16 place-items-center rounded-2xl bg-blue-50 text-3xl">
                ✦
              </div>
              <h2 className="text-xl font-semibold">有什么可以帮你？</h2>
              <p className="mt-2 max-w-md text-sm leading-6 text-slate-500">
                我会先检索你有权限访问的企业资料，再反思检索结果和回答是否充分。
              </p>
              <div className="mt-6 flex flex-wrap justify-center gap-2">
                {["年假怎么申请？", "公司 WiFi 连不上怎么办？"].map(
                  (sample) => (
                    <button
                      key={sample}
                      type="button"
                      onClick={() => setQuestion(sample)}
                      className="rounded-full border border-slate-200 px-4 py-2 text-sm text-slate-600 hover:border-accent hover:text-accent"
                    >
                      {sample}
                    </button>
                  ),
                )}
              </div>
            </div>
          ) : (
            messages.map((message, index) => (
              <article
                key={`${index}-${message.role}`}
                className={`flex gap-3 ${message.role === "user" ? "justify-end" : "justify-start"}`}
              >
                {message.role === "assistant" && (
                  <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-accent text-sm font-bold text-white">
                    AI
                  </div>
                )}
                <div
                  className={`max-w-[85%] rounded-2xl px-4 py-3 leading-7 ${
                    message.role === "user"
                      ? "bg-accent text-white"
                      : "bg-slate-50 text-ink"
                  }`}
                >
                  {message.content || (busy ? " " : "未收到回答")}
                  {message.fallback && (
                    <p className="mt-2 text-xs text-amber-700">
                      知识库资料不足
                    </p>
                  )}
                  {!!message.sources?.length && (
                    <details className="mt-3 border-t border-slate-200 pt-2 text-sm">
                      <summary className="cursor-pointer font-medium text-slate-600">
                        参考来源 ({message.sources.length})
                      </summary>
                      <ul className="mt-2 space-y-2 text-xs leading-5 text-slate-500">
                        {message.sources.map((source, sourceIndex) => (
                          <li key={`${source.filename}-${sourceIndex}`}>
                            <strong className="text-slate-700">
                              {source.filename}
                            </strong>
                            <p>{source.preview}</p>
                          </li>
                        ))}
                      </ul>
                    </details>
                  )}
                </div>
                {message.role === "user" && (
                  <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-slate-200 text-sm font-semibold text-slate-600">
                    {(message.userName ?? userName).slice(0, 1)}
                  </div>
                )}
              </article>
            ))
          )}
          {status && (
            <p className="pl-12 text-sm text-slate-400" aria-live="polite">
              {status}
            </p>
          )}
          <div ref={scrollRef} />
        </section>

        <form
          onSubmit={submit}
          className="border-t border-slate-100 bg-white px-5 py-5 sm:px-9"
        >
          <div className="flex items-end gap-3 rounded-2xl border border-slate-200 bg-white p-2 shadow-sm focus-within:border-accent">
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.shiftKey) {
                  event.preventDefault();
                  event.currentTarget.form?.requestSubmit();
                }
              }}
              rows={1}
              maxLength={4000}
              placeholder="输入问题… (Shift + Enter 换行)"
              className="max-h-32 min-h-11 flex-1 resize-y bg-transparent px-3 py-2 outline-none placeholder:text-slate-400"
            />
            <button
              type="submit"
              disabled={busy || !question.trim()}
              className="rounded-xl bg-accent px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {busy ? "思考中" : "发送"}
            </button>
          </div>
          <p className="mt-3 text-center text-xs text-slate-400">
            演示身份仅用于本地 RBAC 验证；上线前请接入正式身份认证。
          </p>
        </form>
      </div>
    </main>
  );
}

function updateLastAssistant(
  messages: Message[],
  update: (message: Message) => Message,
): Message[] {
  const next = [...messages];
  let index = next.length - 1;
  while (index >= 0 && next[index].role !== "assistant") index -= 1;
  if (index >= 0) next[index] = update(next[index]);
  return next;
}

function replaceLastAssistant(messages: Message[], content: string): Message[] {
  return updateLastAssistant(messages, (message) => ({ ...message, content }));
}
