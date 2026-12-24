"use client";

import { useEffect, useState } from "react";
import type { ChangeEvent } from "react";
import { useRouter } from "next/navigation";
import ChatWindow from "@/components/ChatWindow";
import Sidebar from "@/components/Sidebar";
import {
  deleteSession,
  streamChat,
  UnauthorizedError,
  uploadFile,
} from "@/lib/api";
import {
  deleteChat,
  ensureChatExists,
  fetchChatMessages,
  fetchUserChats,
  saveMessage,
} from "@/lib/chatStorage";
import { supabase } from "@/lib/supabase";
import type { ChatSummary, Message, UploadedFile } from "@/types/chat";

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

  useEffect(() => {
    if (!authReady || !userId) return;

    let active = true;
    setLoadingChats(true);
    void fetchUserChats()
      .then((list) => {
        if (active) setChats(list);
      })
      .catch(() => {})
      .finally(() => {
        if (active) setLoadingChats(false);
      });

    return () => {
      active = false;
    };
  }, [authReady, userId]);

  async function refreshChats() {
    try {
      setChats(await fetchUserChats());
    } catch {
      // Keep existing list if background refresh fails
    }
  }

  async function getValidAccessToken(): Promise<string> {
    const { data } = await supabase.auth.getSession();
    const token = data.session?.access_token || accessToken;
    if (!token) {
      router.replace("/login");
      throw new Error("Please sign in to continue.");
    }
    return token;
  }

  function getActiveSessionId(): string {
    if (sessionId) return sessionId;
    const generated = crypto.randomUUID();
    setSessionId(generated);
    return generated;
  }

  async function handleSignOut() {
    await supabase.auth.signOut();
    router.replace("/login");
  }

  async function handleSelectChat(chatId: string) {
    if (loading || uploading || chatId === sessionId) return;
    setError("");
    setPendingFiles([]);
    setSessionId(chatId);
    try {
      setMessages(await fetchChatMessages(chatId));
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
        .then((token) => deleteSession(chatId, token))
        .catch(() => {});

      if (chatId === sessionId) {
        setSessionId(crypto.randomUUID());
        setMessages([]);
        setPendingFiles([]);
        setInput("");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete chat.");
    }
  }

  async function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || loading || uploading) return;

    const activeSessionId = getActiveSessionId();
    setUploading(true);
    setError("");

    try {
      const token = await getValidAccessToken();
      const uploaded = await uploadFile(activeSessionId, file, token);
      setPendingFiles((prev) => [...prev, uploaded]);
    } catch (err) {
      if (err instanceof UnauthorizedError) router.replace("/login");
      setError(err instanceof Error ? err.message : "Failed to upload file.");
    } finally {
      setUploading(false);
    }
  }

  async function handleSendMessage(text: string) {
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
      const { reply, sources } = await streamChat({
        sessionId: activeSessionId,
        fileIds: fileIdsForTurn,
        messages: updatedMessages,
        token,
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

      if (userId) {
        try {
          await ensureChatExists(activeSessionId, userId, userMessage.content);
          await saveMessage(activeSessionId, userId, userMessage);
          await saveMessage(activeSessionId, userId, {
            role: "assistant",
            content: reply,
            sources,
          });
          await refreshChats();
        } catch {
          // Do not discard the visible reply if background persistence fails.
        }
      }
    } catch (err) {
      if (err instanceof UnauthorizedError) router.replace("/login");
      setError(err instanceof Error ? err.message : "Something went wrong.");
      setMessages(messages);
      setPendingFiles(filesForTurn);
      setInput(text);
    } finally {
      setLoading(false);
    }
  }

  function handleNewChat() {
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
      <Sidebar
        chats={chats}
        activeChatId={sessionId}
        loadingChats={loadingChats}
        disabled={loading || uploading}
        userEmail={userEmail}
        onNewChat={handleNewChat}
        onSelectChat={(id) => void handleSelectChat(id)}
        onDeleteChat={(id) => void handleDeleteChat(id)}
        onSignOut={() => void handleSignOut()}
      />

      <ChatWindow
        messages={messages}
        input={input}
        loading={loading}
        uploading={uploading}
        pendingFiles={pendingFiles}
        error={error}
        onInputChange={setInput}
        onSendMessage={(text) => void handleSendMessage(text)}
        onFileChange={(event) => void handleFileChange(event)}
        onNewChat={handleNewChat}
        onSignOut={() => void handleSignOut()}
      />
    </div>
  );
}
