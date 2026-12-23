
"use client";

import { useEffect, useRef, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import { useRouter } from "next/navigation";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { supabase } from "@/lib/supabase";
import {
  deleteChat,
  ensureChatExists,
  fetchChatMessages,
  fetchUserChats,
  saveMessage,
} from "@/lib/chatStorage";
import type { ChatSummary } from "@/lib/chatStorage";

type Message = {
  role: "user" | "assistant";
  content: string;
  attachments?: string[];
  sources?: string[];
};

type UploadedFile = {
  file_id: string;
  name: string;
  chunks: number;
};

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export default function Home() {
  const router = useRouter();
  const [authReady, setAuthReady] = useState(false);
  const [userId, setUserId] = useState("");
  const [userEmail, setUserEmail] = useState("");
  const [accessToken, setAccessToken] = useState("");
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [loadingChats, setLoadingChats] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [pendingFiles, setPendingFiles] = useState<UploadedFile[]>([]);
  const [sessionId, setSessionId] = useState("");
  const [error, setError] = useState("");

  const bottomRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    setSessionId(crypto.randomUUID());

    let active = true;

    void supabase.auth.getSession().then(({ data }) => {
      if (!active) return;
      const session = data.session;
      if (!session) {
        router.replace("/login");
        return;
      }
      setUserId(session.user.id);
      setUserEmail(session.user.email || "");
      setAccessToken(session.access_token);
      setAuthReady(true);
    });

    const {
      data: { subscription },
    } = supabase.auth.onAuthStateChange((_event, session) => {
      if (!active) return;
      if (!session) {
        setAccessToken("");
        setUserId("");
        setUserEmail("");
        setChats([]);
        router.replace("/login");
        return;
      }
      setUserId(session.user.id);
      setUserEmail(session.user.email || "");
      setAccessToken(session.access_token);
      setAuthReady(true);
    });

    return () => {
      active = false;
      subscription.unsubscribe();
    };
  }, [router]);

  async function getValidAccessToken(): Promise<string> {
    const { data } = await supabase.auth.getSession();
    const token = data.session?.access_token || accessToken;
    if (!token) {
      router.replace("/login");
      throw new Error("Please sign in to continue.");
    }
    return token;
  }

  async function refreshChats() {
    try {
      const list = await fetchUserChats();
      setChats(list);
    } catch {
      // Keep existing list if background refresh fails
    }
  }

  useEffect(() => {
    if (!authReady || !userId) return;

    let active = true;
    setLoadingChats(true);
    void fetchUserChats()
      .then((list) => {
        if (active) setChats(list);
      })
      .catch(() => { })
      .finally(() => {
        if (active) setLoadingChats(false);
      });

    return () => {
      active = false;
    };
  }, [authReady, userId]);

  async function handleSignOut() {
    await supabase.auth.signOut();
    router.replace("/login");
  }

  async function selectChat(chatId: string) {
    if (loading || uploading || chatId === sessionId) return;
    setError("");
    setPendingFiles([]);
    setSessionId(chatId);
    try {
      const loaded = await fetchChatMessages(chatId);
      setMessages(loaded);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to load chat history."
      );
    }
  }

  async function handleDeleteChat(chatId: string) {
    if (loading || uploading) return;
    setError("");

    try {
      await deleteChat(chatId);
      setChats((prev) => prev.filter((c) => c.id !== chatId));

      void getValidAccessToken()
        .then((token) =>
          fetch(`${API_URL}/session/${encodeURIComponent(chatId)}`, {
            method: "DELETE",
            headers: {
              Authorization: `Bearer ${token}`,
            },
          })
        )
        .catch(() => { });

      if (chatId === sessionId) {
        setSessionId(crypto.randomUUID());
        setMessages([]);
        setPendingFiles([]);
        setInput("");
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to delete chat."
      );
    }
  }

  function getActiveSessionId(): string {
    if (sessionId) return sessionId;
    const generated = crypto.randomUUID();
    setSessionId(generated);
    return generated;
  }

  // Automatically scroll to the latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  // Upload a PDF, DOCX, or image file to FastAPI for this session
  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || loading || uploading) return;

    const activeSessionId = getActiveSessionId();
    const formData = new FormData();
    formData.append("session_id", activeSessionId);
    formData.append("file", file);

    setUploading(true);
    setError("");

    try {
      const token = await getValidAccessToken();
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${token}`,
        },
        body: formData,
      });

      if (response.status === 401) {
        router.replace("/login");
        throw new Error("Session expired. Please sign in again.");
      }

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to upload file."
        );
      }

      const data = await response.json();
      setPendingFiles((prev) => [
        ...prev,
        {
          file_id: typeof data.file_id === "string" ? data.file_id : "",
          name: typeof data.filename === "string" ? data.filename : file.name,
          chunks: typeof data.chunks === "number" ? data.chunks : 0,
        },
      ]);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to upload file."
      );
    } finally {
      setUploading(false);
    }
  }

  // Send the user's message to FastAPI and stream the SSE response
  async function sendMessage(text: string) {
    if (!text.trim() || loading || uploading) return;

    const activeSessionId = getActiveSessionId();
    const filesForTurn = pendingFiles;
    const fileIdsForTurn = filesForTurn
      .map((f) => f.file_id)
      .filter((id) => Boolean(id));

    const userMessage: Message = {
      role: "user",
      content: text.trim(),
      attachments: filesForTurn.map((f) => f.name),
    };

    const updatedMessages = [...messages, userMessage];

    setMessages(updatedMessages);
    setPendingFiles([]);
    setInput("");
    setLoading(true);
    setError("");

    try {
      const token = await getValidAccessToken();
      const response = await fetch(`${API_URL}/chat/stream`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${token}`,
        },
        body: JSON.stringify({
          session_id: activeSessionId,
          file_ids: fileIdsForTurn.length > 0 ? fileIdsForTurn : null,
          messages: updatedMessages.map(({ role, content }) => ({
            role,
            content,
          })),
        }),
      });

      if (response.status === 401) {
        router.replace("/login");
        throw new Error("Session expired. Please sign in again.");
      }

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));

        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to get a response."
        );
      }

      if (!response.body) {
        throw new Error("Streaming is not supported by this browser.");
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamedReply = "";
      let finalSources: string[] = [];

      const processEventBlock = (block: string) => {
        const dataLines = block
          .split(/\r?\n/)
          .filter((line) => line.startsWith("data:"))
          .map((line) => line.slice(5).trimStart());

        if (dataLines.length === 0) return;

        const payload = JSON.parse(dataLines.join("\n")) as {
          type?: string;
          content?: string;
          sources?: unknown;
          detail?: string;
        };

        if (payload.type === "error") {
          throw new Error(payload.detail || "Unable to get a response.");
        }

        if (payload.type === "token" && typeof payload.content === "string") {
          streamedReply += payload.content;
          setMessages([
            ...updatedMessages,
            {
              role: "assistant",
              content: streamedReply,
              sources: finalSources,
            },
          ]);
        }

        if (payload.type === "done") {
          finalSources = Array.isArray(payload.sources)
            ? payload.sources.filter(
              (src): src is string => typeof src === "string"
            )
            : [];
          setMessages([
            ...updatedMessages,
            {
              role: "assistant",
              content: streamedReply,
              sources: finalSources,
            },
          ]);
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const blocks = buffer.split(/\r?\n\r?\n/);
        buffer = blocks.pop() ?? "";

        for (const block of blocks) {
          if (block.trim()) {
            processEventBlock(block);
          }
        }
      }

      if (buffer.trim()) {
        processEventBlock(buffer);
      }

      if (!streamedReply) {
        throw new Error("The AI returned an empty response.");
      }

      if (userId) {
        try {
          await ensureChatExists(activeSessionId, userId, userMessage.content);
          await saveMessage(activeSessionId, userId, userMessage);
          await saveMessage(activeSessionId, userId, {
            role: "assistant",
            content: streamedReply,
            sources: finalSources,
          });
          await refreshChats();
        } catch {
          // Do not discard the visible reply if background persistence fails.
        }
      }
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong."
      );

      // Restore the message and pending attachments so the user can retry
      setMessages(messages);
      setPendingFiles(filesForTurn);
      setInput(text);
    } finally {
      setLoading(false);
    }
  }

  // Handle form submission
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void sendMessage(input);
  }

  // Start a fresh conversation without deleting saved history
  function newChat() {
    if (loading || uploading) return;

    setSessionId(crypto.randomUUID());
    setMessages([]);
    setPendingFiles([]);
    setInput("");
    setError("");
  }

  if (!authReady) {
    return (
      <div className="flex h-dvh items-center justify-center bg-[#171717] text-neutral-400">
        Loading workspace...
      </div>
    );
  }

  return (
    <div className="flex h-dvh bg-[#171717] text-white">

      {/* Sidebar */}
      <aside className="hidden w-64 flex-col bg-[#101010] p-4 md:flex">
        <h1 className="mb-6 text-xl font-bold">
          ✳ AI Assistant
        </h1>

        <button
          onClick={newChat}
          disabled={loading || uploading}
          className="rounded-lg border border-neutral-700
                     p-3 text-left hover:bg-neutral-800
                     disabled:opacity-50"
        >
          + New Chat
        </button>

        <p className="mt-6 text-xs text-neutral-500">
          CHAT HISTORY
        </p>

        <div className="mt-2 min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
          {loadingChats && (
            <p className="px-2 py-1 text-xs text-neutral-500">
              Loading chats...
            </p>
          )}
          {!loadingChats && chats.length === 0 && (
            <p className="px-2 py-1 text-xs text-neutral-500">
              No saved chats yet
            </p>
          )}
          {chats.map((chat) => {
            const isActive = chat.id === sessionId;
            return (
              <div
                key={chat.id}
                className={`group flex items-center justify-between gap-1 rounded-lg px-2.5 py-2 text-sm ${isActive
                    ? "bg-neutral-800 text-white"
                    : "text-neutral-300 hover:bg-neutral-900"
                  }`}
              >
                <button
                  type="button"
                  onClick={() => void selectChat(chat.id)}
                  disabled={loading || uploading}
                  className="min-w-0 flex-1 truncate text-left"
                  title={chat.title}
                >
                  {chat.title}
                </button>
                <button
                  type="button"
                  onClick={() => void handleDeleteChat(chat.id)}
                  disabled={loading || uploading}
                  aria-label={`Delete ${chat.title}`}
                  title="Delete chat"
                  className="shrink-0 rounded px-1.5 py-0.5 text-xs text-neutral-500 opacity-0 transition hover:bg-neutral-700 hover:text-red-400 group-hover:opacity-100"
                >
                  ✕
                </button>
              </div>
            );
          })}
        </div>

        <p className="mt-3 text-xs text-neutral-500">
          Supports PDF, DOCX & Image OCR
        </p>

        <div className="mt-auto space-y-3 border-t border-neutral-800 pt-4">
          {userEmail && (
            <p className="truncate text-xs text-neutral-400" title={userEmail}>
              {userEmail}
            </p>
          )}
          <button
            type="button"
            onClick={() => void handleSignOut()}
            className="w-full rounded-lg border border-neutral-700 px-3 py-2 text-left text-xs text-neutral-300 hover:bg-neutral-800"
          >
            Sign Out
          </button>
          <div className="text-xs text-neutral-500">
            Powered by Groq & Pinecone
          </div>
        </div>
      </aside>

      {/* Main chat area */}
      <main className="flex min-w-0 flex-1 flex-col">

        {/* Header */}
        <header className="flex items-center justify-between
                           border-b border-neutral-800 p-4">
          <h2 className="font-semibold">
            AI Assistant
          </h2>

          <div className="flex items-center gap-2 md:hidden">
            <button
              onClick={newChat}
              disabled={loading || uploading}
              className="rounded-lg border border-neutral-700
                         px-3 py-2 text-sm
                         disabled:opacity-50"
            >
              New Chat
            </button>
            <button
              type="button"
              onClick={() => void handleSignOut()}
              className="rounded-lg border border-neutral-700
                         px-3 py-2 text-sm text-neutral-300"
            >
              Sign Out
            </button>
          </div>
        </header>

        {/* Messages */}
        <div className="flex-1 overflow-y-auto">
          <div className="mx-auto flex min-h-full max-w-3xl
                          flex-col px-4 py-6">

            {/* Welcome screen */}
            {messages.length === 0 && (
              <div className="m-auto w-full py-10 text-center">
                <div className="mb-4 text-5xl">✳</div>

                <h2 className="mb-3 text-3xl font-semibold">
                  How can I help you?
                </h2>

                <p className="text-neutral-400">
                  Ask me anything, and let's learn together.
                </p>

                <div className="mt-8 flex flex-wrap
                                justify-center gap-3">
                  {[
                    "Explain Python",
                    "What is an API?",
                    "Help me learn programming",
                    "Tell me a fun fact",
                  ].map((question) => (
                    <button
                      key={question}
                      onClick={() => void sendMessage(question)}
                      disabled={loading}
                      className="rounded-xl border border-neutral-700
                                 px-4 py-3 text-sm
                                 hover:bg-neutral-800
                                 disabled:opacity-50"
                    >
                      {question}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Display conversation */}
            {messages.map((message, index) => (
              <div
                key={index}
                className={`mb-6 flex ${message.role === "user"
                  ? "justify-end"
                  : "justify-start"
                  }`}
              >
                {message.role === "assistant" && (
                  <div className="mr-3 flex h-8 w-8 shrink-0
                                  items-center justify-center
                                  rounded-full bg-emerald-700">
                    ✳
                  </div>
                )}

                <div
                  className={`max-w-[85%] break-words leading-relaxed ${message.role === "user"
                    ? "whitespace-pre-wrap rounded-2xl bg-neutral-700 px-4 py-3"
                    : "min-w-0 flex-1 py-1 text-neutral-100"
                    }`}
                >
                  {message.role === "assistant" ? (
                    <>
                      <div className="markdown-body">
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          components={{
                            table: ({ children }) => (
                              <div className="my-3 overflow-x-auto">
                                <table>{children}</table>
                              </div>
                            ),
                            a: ({ href, children }) => (
                              <a
                                href={href}
                                target="_blank"
                                rel="noopener noreferrer"
                              >
                                {children}
                              </a>
                            ),
                          }}
                        >
                          {message.content}
                        </ReactMarkdown>
                      </div>
                      {message.sources && message.sources.length > 0 && (
                        <div className="mt-3 flex flex-wrap gap-1.5">
                          {message.sources.map((src) => (
                            <span
                              key={src}
                              className="rounded-md border border-neutral-700 bg-neutral-800/80 px-2 py-0.5 text-xs text-neutral-400"
                            >
                              {src}
                            </span>
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <>
                      {message.attachments && message.attachments.length > 0 && (
                        <div className="mb-1.5 flex flex-wrap gap-1.5">
                          {message.attachments.map((fileName, idx) => (
                            <span
                              key={`${fileName}-${idx}`}
                              className="rounded-md bg-neutral-800/90 px-2 py-0.5 text-xs text-neutral-300"
                            >
                              📎 {fileName}
                            </span>
                          ))}
                        </div>
                      )}
                      {message.content}
                    </>
                  )}
                </div>
              </div>
            ))}

            {/* Loading indicator before first streamed token */}
            {loading && messages[messages.length - 1]?.role !== "assistant" && (
              <div className="animate-pulse text-neutral-400">
                Assistant is thinking...
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </div>

        {/* Message input */}
        <div className="mx-auto w-full max-w-3xl px-4 pb-4">

          {pendingFiles.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-2">
              {pendingFiles.map((file, idx) => (
                <span
                  key={`${file.file_id || file.name}-${idx}`}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-700/60 bg-neutral-800 px-2.5 py-1 text-xs text-neutral-200"
                >
                  <span>📎 {file.name}</span>
                  <span className="text-neutral-400">({file.chunks} chunks)</span>
                </span>
              ))}
            </div>
          )}

          {uploading && (
            <p className="mb-2 animate-pulse text-xs text-neutral-400">
              Processing and indexing file...
            </p>
          )}

          {error && (
            <p role="alert" className="mb-3 text-sm text-red-400">
              {error}
            </p>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.png,.jpg,.jpeg"
            onChange={(event) => void handleFileChange(event)}
            className="hidden"
          />

          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-3 rounded-2xl
                       border border-neutral-700
                       bg-neutral-800 p-3"
          >
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={loading || uploading}
              title="Upload PDF, DOCX, or Image (PNG/JPG/JPEG)"
              aria-label="Upload document or image"
              className="flex h-10 w-10 shrink-0 items-center justify-center
                         rounded-xl border border-neutral-600
                         text-lg text-neutral-200
                         hover:bg-neutral-700
                         disabled:opacity-30"
            >
              +
            </button>

            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask anything or upload a PDF, DOCX, or image..."
              aria-label="Your message"
              rows={2}
              maxLength={20000}
              onKeyDown={(event) => {
                if (
                  event.key === "Enter" &&
                  !event.shiftKey &&
                  !event.nativeEvent.isComposing
                ) {
                  event.preventDefault();
                  void sendMessage(input);
                }
              }}
              className="max-h-40 min-w-0 flex-1 resize-none
                         bg-transparent p-2 text-white
                         outline-none placeholder:text-neutral-500"
            />

            <button
              type="submit"
              aria-label="Send message"
              disabled={loading || uploading || !input.trim()}
              className="h-10 w-10 shrink-0 rounded-xl
                         bg-white text-xl font-bold text-black
                         hover:bg-neutral-200
                         disabled:opacity-30"
            >
              ↑
            </button>
          </form>

          <p className="mt-3 text-center text-xs text-neutral-500">
            AI can make mistakes. Verify important information.
          </p>
        </div>
      </main>
    </div>
  );
}
