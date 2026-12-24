import type { Message, UploadedFile } from "@/types/chat";

const API_URL = (
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000"
).replace(/\/$/, "");

export class UnauthorizedError extends Error {
  constructor(message = "Session expired. Please sign in again.") {
    super(message);
    this.name = "UnauthorizedError";
  }
}

export async function uploadFile(
  sessionId: string,
  file: File,
  token: string
): Promise<UploadedFile> {
  const formData = new FormData();
  formData.append("session_id", sessionId);
  formData.append("file", file);

  const response = await fetch(`${API_URL}/upload`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
    },
    body: formData,
  });

  if (response.status === 401) {
    throw new UnauthorizedError();
  }

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(
      typeof data.detail === "string" ? data.detail : "Unable to upload file."
    );
  }

  const data = await response.json();
  return {
    file_id: typeof data.file_id === "string" ? data.file_id : "",
    name: typeof data.filename === "string" ? data.filename : file.name,
    chunks: typeof data.chunks === "number" ? data.chunks : 0,
  };
}

export async function streamChat(params: {
  sessionId?: string;
  fileIds?: string[];
  messages: Message[];
  token: string;
  endpoint?: string;
  onToken: (fullReply: string) => void;
  onDone: (fullReply: string, sources: string[]) => void;
}): Promise<{ reply: string; sources: string[] }> {
  const {
    sessionId,
    fileIds = [],
    messages,
    token,
    endpoint = "/chat/stream",
    onToken,
    onDone,
  } = params;

  const response = await fetch(`${API_URL}${endpoint}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({
      ...(sessionId ? { session_id: sessionId } : {}),
      file_ids: fileIds.length > 0 ? fileIds : null,
      messages: messages.map(({ role, content }) => ({ role, content })),
    }),
  });

  if (response.status === 401) {
    throw new UnauthorizedError();
  }

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(
      typeof data.detail === "string" ? data.detail : "Unable to get a response."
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
      onToken(streamedReply);
    }

    if (payload.type === "done") {
      finalSources = Array.isArray(payload.sources)
        ? payload.sources.filter((src): src is string => typeof src === "string")
        : [];
      onDone(streamedReply, finalSources);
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

  return { reply: streamedReply, sources: finalSources };
}

export async function deleteSession(
  sessionId: string,
  token: string
): Promise<void> {
  await fetch(`${API_URL}/session/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
    headers: {
      Authorization: `Bearer ${token}`,
    },
  });
}
