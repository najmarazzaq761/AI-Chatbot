export type Message = {
  role: "user" | "assistant";
  content: string;
  attachments?: string[];
  sources?: string[];
};

export type UploadedFile = {
  file_id: string;
  name: string;
  chunks: number;
};

export type ChatSummary = {
  id: string;
  title: string;
  updated_at: string;
};
