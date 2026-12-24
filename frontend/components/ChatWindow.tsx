"use client";

import { useEffect, useRef } from "react";
import type { ChangeEvent, FormEvent } from "react";
import Link from "next/link";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Message, UploadedFile } from "@/types/chat";

const DEFAULT_QUICK_PROMPTS = [
  "Explain Python",
  "What is an API?",
  "Help me learn programming",
  "Tell me a fun fact",
];

type ChatWindowProps = {
  messages: Message[];
  input: string;
  loading: boolean;
  uploading?: boolean;
  pendingFiles?: UploadedFile[];
  error: string;
  title?: string;
  welcomeTitle?: string;
  welcomeSubtitle?: string;
  placeholder?: string;
  quickPrompts?: string[];
  allowUpload?: boolean;
  mobileSwitchHref?: string;
  mobileSwitchLabel?: string;
  onInputChange: (value: string) => void;
  onSendMessage: (text: string) => void;
  onFileChange?: (event: ChangeEvent<HTMLInputElement>) => void;
  onNewChat: () => void;
  onSignOut: () => void;
};

export default function ChatWindow({
  messages,
  input,
  loading,
  uploading = false,
  pendingFiles = [],
  error,
  title = "AI Assistant",
  welcomeTitle = "How can I help you?",
  welcomeSubtitle = "Ask me anything, and let's learn together.",
  placeholder = "Ask anything or upload a PDF, DOCX, or image...",
  quickPrompts = DEFAULT_QUICK_PROMPTS,
  allowUpload = true,
  mobileSwitchHref = "/databiqs",
  mobileSwitchLabel = "Databiqs",
  onInputChange,
  onSendMessage,
  onFileChange,
  onNewChat,
  onSignOut,
}: ChatWindowProps) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onSendMessage(input);
  }

  const busy = loading || uploading;

  return (
    <main className="flex min-w-0 flex-1 flex-col">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-neutral-800 p-4">
        <div className="flex items-center gap-3">
          <Link
            href={mobileSwitchHref}
            className="rounded-lg border border-emerald-700/60 bg-emerald-950/40 px-2.5 py-1 text-xs font-medium text-emerald-300 md:hidden"
          >
            {mobileSwitchLabel}
          </Link>
          <h2 className="font-semibold">{title}</h2>
        </div>

        <div className="flex items-center gap-2 md:hidden">
          <button
            onClick={onNewChat}
            disabled={busy}
            className="rounded-lg border border-neutral-700 px-3 py-2 text-sm disabled:opacity-50"
          >
            New Chat
          </button>
          <button
            type="button"
            onClick={onSignOut}
            className="rounded-lg border border-neutral-700 px-3 py-2 text-sm text-neutral-300"
          >
            Sign Out
          </button>
        </div>
      </header>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto">
        <div className="mx-auto flex min-h-full max-w-3xl flex-col px-4 py-6">
          {messages.length === 0 && (
            <div className="m-auto w-full py-10 text-center">
              <div className="mb-4 text-5xl">✳</div>
              <h2 className="mb-3 text-3xl font-semibold">
                {welcomeTitle}
              </h2>
              <p className="text-neutral-400">{welcomeSubtitle}</p>

              <div className="mt-8 flex flex-wrap justify-center gap-3">
                {quickPrompts.map((question) => (
                  <button
                    key={question}
                    onClick={() => onSendMessage(question)}
                    disabled={busy}
                    className="rounded-xl border border-neutral-700 px-4 py-3 text-sm hover:bg-neutral-800 disabled:opacity-50"
                  >
                    {question}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((message, index) => (
            <div
              key={index}
              className={`mb-6 flex ${
                message.role === "user" ? "justify-end" : "justify-start"
              }`}
            >
              {message.role === "assistant" && (
                <div className="mr-3 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-700">
                  ✳
                </div>
              )}

              <div
                className={`max-w-[85%] break-words leading-relaxed ${
                  message.role === "user"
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

        {allowUpload && onFileChange && (
          <input
            ref={fileInputRef}
            type="file"
            accept=".pdf,.docx,.png,.jpg,.jpeg"
            onChange={onFileChange}
            className="hidden"
          />
        )}

        <form
          onSubmit={handleSubmit}
          className="flex items-end gap-3 rounded-2xl border border-neutral-700 bg-neutral-800 p-3"
        >
          {allowUpload && (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={busy}
              title="Upload PDF, DOCX, or Image (PNG/JPG/JPEG)"
              aria-label="Upload document or image"
              className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-neutral-600 text-lg text-neutral-200 hover:bg-neutral-700 disabled:opacity-30"
            >
              +
            </button>
          )}

          <textarea
            value={input}
            onChange={(event) => onInputChange(event.target.value)}
            placeholder={placeholder}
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
                onSendMessage(input);
              }
            }}
            className="max-h-40 min-w-0 flex-1 resize-none bg-transparent p-2 text-white outline-none placeholder:text-neutral-500"
          />

          <button
            type="submit"
            aria-label="Send message"
            disabled={busy || !input.trim()}
            className="h-10 w-10 shrink-0 rounded-xl bg-white text-xl font-bold text-black hover:bg-neutral-200 disabled:opacity-30"
          >
            ↑
          </button>
        </form>

        <p className="mt-3 text-center text-xs text-neutral-500">
          AI can make mistakes. Verify important information.
        </p>
      </div>
    </main>
  );
}
