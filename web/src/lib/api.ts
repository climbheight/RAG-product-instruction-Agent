/** 与 api/server.py 一一对应的类型与请求封装。字段名保持 snake_case，避免两套命名互相翻译出错。 */

export type Product = {
  doc_id: string;
  label: string;
  brand: string;
  product: string;
  category: string;
  has_pdf: boolean;
};

export type Ref = {
  n: number;
  id: string;
  doc_id: string;
  book: string;
  section: string;
  page: number;
  page_end: number;
  text: string;
  score: number;
};

export type Figure = {
  id: string;
  doc_id: string;
  page: number;
  caption: string;
  doc_title: string;
  score: number;
  url: string;
};

export type MemoryMeta = {
  summary_used?: boolean;
  covered_turns?: number;
  compressed_now?: number;
  degraded?: boolean;
  truncated?: boolean;
  chars?: number;
  turns_total?: number;
};

export type Turn = {
  q: string;
  answer: string;
  refs: Ref[];
  figures: Figure[];
  trace: string[];
  error?: boolean;
  error_code?: string | null;
  pending?: boolean;
  elapsed?: number;
  memory?: MemoryMeta;
};

export type Conversation = { id: string; title: string; updated_at: string };

export type StoreInfo = {
  id: string;
  label: string;
  strategy: string;
  strategy_desc: string;
  persist_dir: string;
  source_root: string;
  chunk_min?: number | null;
  chunk_max?: number | null;
  overlap?: number | null;
  readonly: boolean;
  built: boolean;
  chunks?: number | null;
  figures?: number | null;
  is_active: boolean;
  is_default: boolean;
};

export type StorePayload = {
  active: string;
  default: string;
  active_label: string;
  env_override?: string | null;
  items: StoreInfo[];
};

export type Status = {
  ready: boolean;
  model: string;
  boot_ms: number;
  products: Product[];
  stats: { chunks?: number; figures?: number };
  context_budget: number;
  conversations: Conversation[];
  store?: StorePayload;
};

async function jfetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  const text = await res.text();
  let data: any = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  if (!res.ok) {
    const msg =
      (data && (data.detail || data.answer || data.error)) ||
      `请求失败（${res.status}）`;
    throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
  }
  return data as T;
}

export const api = {
  status: () => jfetch<Status>("/api/status"),

  stores: () => jfetch<StorePayload>("/api/stores"),

  switchStore: (storeId: string, persist = false) =>
    jfetch<{
      ok: boolean;
      active: string;
      persisted: boolean;
      stats: { chunks: number; figures: number };
      store: StorePayload;
    }>("/api/stores/active", {
      method: "POST",
      body: JSON.stringify({ store_id: storeId, persist }),
    }),

  conversations: () =>
    jfetch<{ items: Conversation[] }>("/api/conversations"),

  createConversation: () =>
    jfetch<{ id: string }>("/api/conversations", { method: "POST" }),

  conversation: (id: string) =>
    jfetch<{ id: string; turns: Turn[] }>(`/api/conversations/${id}`),

  deleteConversation: (id: string) =>
    jfetch<{ ok: boolean }>(`/api/conversations/${id}`, { method: "DELETE" }),

  chat: (payload: { q: string; doc_id: string; conversation_id: string }) =>
    jfetch<{
      conversation_id: string;
      answer: string;
      refs: Ref[];
      figures: Figure[];
      trace: string[];
      memory: MemoryMeta;
      error: boolean;
      error_code?: string | null;
      note?: string;
      path?: string[];
      elapsed_ms: number;
    }>("/api/chat", { method: "POST", body: JSON.stringify(payload) }),

  pageUrl: (docId: string, page: number) => `/api/page/${docId}/${page}`,
};
