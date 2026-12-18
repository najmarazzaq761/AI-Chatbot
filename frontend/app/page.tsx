
"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

type Message = {
  role: "user" | "assistant";
  content: string;
};

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const bottomRef = useRef<HTMLDivElement>(null);

  // Automatically scroll to the latest message
  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  // Send the user's message to FastAPI
  async function sendMessage(text: string) {
    if (!text.trim() || loading) return;

    const userMessage: Message = {
      role: "user",
      content: text.trim(),
    };

    const updatedMessages = [...messages, userMessage];

    setMessages(updatedMessages);
    setInput("");
    setLoading(true);
    setError("");

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          messages: updatedMessages,
        }),
      });

      if (!response.ok) {
        const data = await response.json().catch(() => ({}));

        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Unable to get a response."
        );
      }

      const data = await response.json();

      const assistantMessage: Message = {
        role: "assistant",
        content: data.reply,
      };

      setMessages([...updatedMessages, assistantMessage]);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Something went wrong."
      );

      // Restore the message so the user can retry
      setMessages(messages);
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

  // Start a fresh conversation
  function newChat() {
    if (loading) return;

    setMessages([]);
    setInput("");
    setError("");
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
          disabled={loading}
          className="rounded-lg border border-neutral-700
                     p-3 text-left hover:bg-neutral-800
                     disabled:opacity-50"
        >
          + New Chat
        </button>

        <p className="mt-8 text-xs text-neutral-500">
          YOUR ASSISTANT
        </p>

        <p className="mt-3 text-sm text-neutral-300">
          General AI Assistant
        </p>

        <div className="mt-auto text-sm text-neutral-500">
          Powered by Groq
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

          <button
            onClick={newChat}
            disabled={loading}
            className="rounded-lg border border-neutral-700
                       px-3 py-2 text-sm md:hidden
                       disabled:opacity-50"
          >
            New Chat
          </button>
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
                  ) : (
                    message.content
                  )}
                </div>
              </div>
            ))}

            {/* Loading indicator */}
            {loading && (
              <div className="animate-pulse text-neutral-400">
                Assistant is thinking...
              </div>
            )}

            <div ref={bottomRef} />
          </div>
        </div>

        {/* Message input */}
        <div className="mx-auto w-full max-w-3xl px-4 pb-4">

          {error && (
            <p role="alert" className="mb-3 text-sm text-red-400">
              {error}
            </p>
          )}

          <form
            onSubmit={handleSubmit}
            className="flex items-end gap-3 rounded-2xl
                       border border-neutral-700
                       bg-neutral-800 p-3"
          >
            <textarea
              value={input}
              onChange={(event) => setInput(event.target.value)}
              placeholder="Ask anything..."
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
              disabled={loading || !input.trim()}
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
