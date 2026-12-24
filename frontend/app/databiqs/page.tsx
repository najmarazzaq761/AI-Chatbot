"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import ChatWindow from "@/components/ChatWindow";
import { streamChat, UnauthorizedError } from "@/lib/api";
import { supabase } from "@/lib/supabase";
import type { Message } from "@/types/chat";

const DATABIQ_PROMPTS = [
  "What does Databiqs do?",
  "What services does Databiqs offer?",
  "How can Databiqs help my business?",
  "How do I contact Databiqs?",
];

export default function DatabiqsPage() {
  const router = useRouter();
  const [authReady, setAuthReady] = useState(false);
  const [userEmail, setUserEmail] = useState("");
  const [accessToken, setAccessToken] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;

    void supabase.auth.getSession().then(({ data }) => {
      if (!active) return;
      const session = data.session;
      if (!session) {
        router.replace("/login");
        return;
      }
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
        setUserEmail("");
        router.replace("/login");
        return;
      }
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

  async function handleSignOut() {
    await supabase.auth.signOut();
    router.replace("/login");
  }

  async function handleSendMessage(text: string) {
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
      const token = await getValidAccessToken();
      await streamChat({
        messages: updatedMessages,
        token,
        endpoint: "/databiqs/chat/stream",
        onToken: (fullReply) => {
          setMessages([
            ...updatedMessages,
            { role: "assistant", content: fullReply, sources: [] },
          ]);
        },
        onDone: (fullReply, finalSources) => {
          setMessages([
            ...updatedMessages,
            { role: "assistant", content: fullReply, sources: finalSources },
          ]);
        },
      });
    } catch (err) {
      if (err instanceof UnauthorizedError) router.replace("/login");
      setError(err instanceof Error ? err.message : "Something went wrong.");
      setMessages(messages);
      setInput(text);
    } finally {
      setLoading(false);
    }
  }

  function handleNewChat() {
    if (loading) return;
    setMessages([]);
    setInput("");
    setError("");
  }

  if (!authReady) {
    return (
      <div className="flex h-dvh items-center justify-center bg-[#171717] text-neutral-400">
        Loading Databiqs Assistant...
      </div>
    );
  }

  return (
    <div className="flex h-dvh bg-[#171717] text-white">
      {/* Left Sidebar with top-left switcher back to General Chatbot */}
      <aside className="hidden w-64 flex-col bg-[#101010] p-4 md:flex">
        <div className="mb-4 flex items-center justify-between gap-2">
          <Link
            href="/"
            className="inline-flex items-center gap-1.5 rounded-lg border border-neutral-700 bg-neutral-900 px-3 py-1.5 text-xs font-medium text-neutral-200 transition hover:bg-neutral-800"
          >
            ← General Chatbot
          </Link>
        </div>

        <h1 className="mb-6 text-xl font-bold">✳ Databiqs AI</h1>

        <button
          onClick={handleNewChat}
          disabled={loading}
          className="rounded-lg border border-neutral-700 p-3 text-left hover:bg-neutral-800 disabled:opacity-50"
        >
          + New Chat
        </button>

        <p className="mt-6 text-xs text-neutral-500">KNOWLEDGE BASE</p>
        <p className="mt-2 text-xs leading-relaxed text-neutral-400">
          Answers questions about Databiqs from databiqs.com. Chats on this
          page are temporary and not saved.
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
            Powered by Groq &amp; Pinecone
          </div>
        </div>
      </aside>

      <ChatWindow
        messages={messages}
        input={input}
        loading={loading}
        error={error}
        title="Databiqs AI Assistant"
        welcomeTitle="Ask about Databiqs"
        welcomeSubtitle="Ask any question about Databiqs services, solutions, and company details."
        placeholder="Ask anything about Databiqs..."
        quickPrompts={DATABIQ_PROMPTS}
        allowUpload={false}
        mobileSwitchHref="/"
        mobileSwitchLabel="← General"
        onInputChange={setInput}
        onSendMessage={(text) => void handleSendMessage(text)}
        onNewChat={handleNewChat}
        onSignOut={() => void handleSignOut()}
      />
    </div>
  );
}
