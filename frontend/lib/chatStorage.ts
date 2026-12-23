import { supabase } from "@/lib/supabase";

export type ChatSummary = {
  id: string;
  title: string;
  updated_at: string;
};

export type ChatMessageRecord = {
  role: "user" | "assistant";
  content: string;
  attachments?: string[];
  sources?: string[];
};

function buildChatTitle(firstMessage: string): string {
  const normalized = firstMessage.replace(/\s+/g, " ").trim();
  if (!normalized) return "New Chat";
  return normalized.length > 50 ? `${normalized.slice(0, 50)}...` : normalized;
}

export async function fetchUserChats(): Promise<ChatSummary[]> {
  const { data, error } = await supabase
    .from("chats")
    .select("id, title, updated_at")
    .order("updated_at", { ascending: false });

  if (error) throw error;
  return (data ?? []) as ChatSummary[];
}

export async function fetchChatMessages(
  chatId: string
): Promise<ChatMessageRecord[]> {
  const { data, error } = await supabase
    .from("messages")
    .select("role, content, attachments, sources")
    .eq("chat_id", chatId)
    .order("created_at", { ascending: true });

  if (error) throw error;

  return (data ?? []).map((row) => ({
    role: row.role === "assistant" ? "assistant" : "user",
    content: String(row.content ?? ""),
    attachments: Array.isArray(row.attachments)
      ? row.attachments.filter((item): item is string => typeof item === "string")
      : [],
    sources: Array.isArray(row.sources)
      ? row.sources.filter((item): item is string => typeof item === "string")
      : [],
  }));
}

export async function ensureChatExists(
  chatId: string,
  userId: string,
  firstMessage: string
): Promise<void> {
  const now = new Date().toISOString();
  const { error } = await supabase.from("chats").upsert(
    {
      id: chatId,
      user_id: userId,
      title: buildChatTitle(firstMessage),
      updated_at: now,
    },
    { onConflict: "id", ignoreDuplicates: true }
  );

  if (error) throw error;
}

export async function saveMessage(
  chatId: string,
  userId: string,
  message: ChatMessageRecord
): Promise<void> {
  const { error: msgError } = await supabase.from("messages").insert({
    chat_id: chatId,
    user_id: userId,
    role: message.role,
    content: message.content,
    attachments: message.attachments ?? [],
    sources: message.sources ?? [],
  });

  if (msgError) throw msgError;

  const { error: chatError } = await supabase
    .from("chats")
    .update({ updated_at: new Date().toISOString() })
    .eq("id", chatId);

  if (chatError) throw chatError;
}

export async function deleteChat(chatId: string): Promise<void> {
  const { error } = await supabase.from("chats").delete().eq("id", chatId);
  if (error) throw error;
}
