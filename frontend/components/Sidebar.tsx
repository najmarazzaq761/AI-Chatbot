"use client";

import Link from "next/link";
import type { ChatSummary } from "@/types/chat";

type SidebarProps = {
  chats: ChatSummary[];
  activeChatId: string;
  loadingChats: boolean;
  disabled: boolean;
  userEmail: string;
  onNewChat: () => void;
  onSelectChat: (chatId: string) => void;
  onDeleteChat: (chatId: string) => void;
  onSignOut: () => void;
};

export default function Sidebar({
  chats,
  activeChatId,
  loadingChats,
  disabled,
  userEmail,
  onNewChat,
  onSelectChat,
  onDeleteChat,
  onSignOut,
}: SidebarProps) {
  return (
    <aside className="hidden w-64 flex-col bg-[#101010] p-4 md:flex">
      <div className="mb-4 flex items-center justify-between gap-2">
        <Link
          href="/databiqs"
          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-700/60 bg-emerald-950/40 px-3 py-1.5 text-xs font-medium text-emerald-300 transition hover:bg-emerald-900/60"
        >
          Databiqs Chatbot →
        </Link>
      </div>

      <h1 className="mb-6 text-xl font-bold">✳ AI Assistant</h1>

      <button
        onClick={onNewChat}
        disabled={disabled}
        className="rounded-lg border border-neutral-700 p-3 text-left hover:bg-neutral-800 disabled:opacity-50"
      >
        + New Chat
      </button>

      <p className="mt-6 text-xs text-neutral-500">CHAT HISTORY</p>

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
          const isActive = chat.id === activeChatId;
          return (
            <div
              key={chat.id}
              className={`group flex items-center justify-between gap-1 rounded-lg px-2.5 py-2 text-sm ${
                isActive
                  ? "bg-neutral-800 text-white"
                  : "text-neutral-300 hover:bg-neutral-900"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelectChat(chat.id)}
                disabled={disabled}
                className="min-w-0 flex-1 truncate text-left"
                title={chat.title}
              >
                {chat.title}
              </button>
              <button
                type="button"
                onClick={() => onDeleteChat(chat.id)}
                disabled={disabled}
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
        Supports PDF, DOCX &amp; Image OCR
      </p>

      <div className="mt-auto space-y-3 border-t border-neutral-800 pt-4">
        {userEmail && (
          <p className="truncate text-xs text-neutral-400" title={userEmail}>
            {userEmail}
          </p>
        )}
        <button
          type="button"
          onClick={onSignOut}
          className="w-full rounded-lg border border-neutral-700 px-3 py-2 text-left text-xs text-neutral-300 hover:bg-neutral-800"
        >
          Sign Out
        </button>
        <div className="text-xs text-neutral-500">
          Powered by Groq &amp; Pinecone
        </div>
      </div>
    </aside>
  );
}
