import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertCircle,
  CheckCircle2,
  ChevronDown,
  Database,
  Layers,
  Loader2,
  Menu,
  Moon,
  SlidersHorizontal,
  Sun,
  Wifi,
  WifiOff,
  X,
} from "lucide-react";
import { api, type Conversation, type Status, type Turn } from "./lib/api";
import { Sidebar } from "./components/Sidebar";
import { Composer } from "./components/Composer";
import { TurnView } from "./components/TurnView";
import { EmptyState } from "./components/EmptyState";
import { Badge, Lightbox, SPRING_SOFT, SPRING_SNAPPY, Tip } from "./components/ui";
import { cn } from "./lib/utils";

type Theme = "light" | "dark";

export default function App() {
  const [status, setStatus] = useState<Status | null>(null);
  const [bootError, setBootError] = useState("");
  const [convs, setConvs] = useState<Conversation[]>([]);
  const [cid, setCid] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [docId, setDocId] = useState("");
  const [pending, setPending] = useState(false);
  const [theme, setTheme] = useState<Theme>(() => {
    try {
      const saved = localStorage.getItem("theme");
      if (saved === "dark" || saved === "light") return saved;
    } catch {
      /* ignore */
    }
    return window.matchMedia("(prefers-color-scheme: dark)").matches
      ? "dark"
      : "light";
  });
  const [drawer, setDrawer] = useState(false);
  const [switchingStore, setSwitchingStore] = useState(false);
  const [storeNotice, setStoreNotice] = useState("");
  const [storeError, setStoreError] = useState("");
  const [zoom, setZoom] = useState<{ src: string; caption: string } | null>(null);

  const feedRef = useRef<HTMLDivElement>(null);
  const savedScrollRef = useRef<number | null>(null);
  const booted = useRef(false);

  /* ------------------------------------------------------------ 主题（修复初版 effect 顺序覆盖 localStorage 的问题） */
  useEffect(() => {
    const prevTop = feedRef.current?.scrollTop;
    document.documentElement.classList.toggle("dark", theme === "dark");
    document
      .querySelector('meta[name="theme-color"]')
      ?.setAttribute("content", theme === "dark" ? "#000000" : "#f5f5f7");
    try {
      localStorage.setItem("theme", theme);
    } catch {
      /* ignore */
    }
    savedScrollRef.current = prevTop ?? null;
  }, [theme]);

  /* 主题切换引起全量重绘后还原滚动位置（老板硬性要求） */
  useLayoutEffect(() => {
    if (savedScrollRef.current !== null && feedRef.current) {
      feedRef.current.scrollTop = savedScrollRef.current;
      savedScrollRef.current = null;
    }
  }, [theme]);

  /* ------------------------------------------------------------ 启动 */
  const refreshConvs = useCallback(async () => {
    const { items } = await api.conversations();
    setConvs(items);
    return items;
  }, []);

  const openConv = useCallback(async (id: string) => {
    setCid(id);
    setDrawer(false);
    try {
      const data = await api.conversation(id);
      setTurns(data.turns);
      requestAnimationFrame(() => {
        if (feedRef.current) feedRef.current.scrollTop = feedRef.current.scrollHeight;
      });
    } catch {
      setTurns([]); // 新建的空会话，404 属正常
      if (feedRef.current) feedRef.current.scrollTop = 0;
    }
  }, []);

  useEffect(() => {
    if (booted.current) return;
    booted.current = true;
    (async () => {
      try {
        const s = await api.status();
        setStatus(s);
        const items = await refreshConvs();
        if (items.length) {
          await openConv(items[0].id);
        } else {
          const created = await api.createConversation();
          setCid(created.id);
          await refreshConvs();
        }
      } catch (e) {
        setBootError(e instanceof Error ? e.message : String(e));
      }
    })();
  }, [openConv, refreshConvs]);

  /* ------------------------------------------------------------ 滚动到底（仅靠近底部时自动跟随，不打断阅读历史） */
  useEffect(() => {
    const el = feedRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 240;
    if (nearBottom) {
      requestAnimationFrame(() =>
        el.scrollTo({ top: el.scrollHeight, behavior: "smooth" })
      );
    }
  }, [turns, pending]);

  /* ------------------------------------------------------------ 发送 */
  const send = useCallback(
    async (q: string) => {
      if (pending) return;
      setPending(true);
      setDrawer(false);

      const placeholder: Turn = {
        q,
        answer: "",
        refs: [],
        figures: [],
        trace: [],
        pending: true,
      };
      setTurns((prev) => [...prev, placeholder]);
      requestAnimationFrame(() => {
        if (feedRef.current) {
          feedRef.current.scrollTo({
            top: feedRef.current.scrollHeight,
            behavior: "smooth",
          });
        }
      });

      try {
        const res = await api.chat({
          q,
          doc_id: docId,
          conversation_id: cid,
        });
        setTurns((prev) => {
          const next = [...prev];
          next[next.length - 1] = {
            q,
            answer: res.answer,
            refs: res.refs,
            figures: res.figures,
            trace: res.trace,
            error: res.error,
            error_code: res.error_code ?? null,
            elapsed: res.elapsed_ms,
            memory: res.memory,
          };
          return next;
        });
        if (res.conversation_id && res.conversation_id !== cid) {
          setCid(res.conversation_id);
        }
        await refreshConvs();
      } catch (e) {
        const msg = e instanceof Error ? e.message : String(e);
        setTurns((prev) => {
          const next = [...prev];
          next[next.length - 1] = {
            q,
            answer: `请求失败：${msg}`,
            refs: [],
            figures: [],
            trace: [],
            error: true,
          };
          return next;
        });
      } finally {
        setPending(false);
      }
    },
    [cid, docId, pending, refreshConvs]
  );

  const newChat = useCallback(async () => {
    if (pending) return;
    const created = await api.createConversation();
    setCid(created.id);
    setTurns([]);
    setDrawer(false);
    if (feedRef.current) feedRef.current.scrollTop = 0;
    await refreshConvs();
  }, [pending, refreshConvs]);

  const removeChat = useCallback(
    async (id: string) => {
      await api.deleteConversation(id);
      const items = await refreshConvs();
      if (id === cid) {
        if (items.length) await openConv(items[0].id);
        else {
          const created = await api.createConversation();
          setCid(created.id);
          setTurns([]);
          await refreshConvs();
        }
      }
    },
    [cid, openConv, refreshConvs]
  );

  const products = status?.products ?? [];

  /* ------------------------------------------------------------ 向量库切换 */
  const changeStore = useCallback(
    async (nextId: string) => {
      if (switchingStore || !status || nextId === status.store?.active) return;
      setSwitchingStore(true);
      setStoreError("");
      try {
        const res = await api.switchStore(nextId);
        const s = await api.status();
        setStatus(s);
        setStoreNotice(
          `已切换向量库：${res.store.active_label}（${res.stats.chunks} 片段 · ${res.stats.figures} 插图）。后续提问使用新库；上方历史回答仍来自切换前的库。`
        );
      } catch (e) {
        setStoreError(e instanceof Error ? e.message : String(e));
      } finally {
        setSwitchingStore(false);
      }
    },
    [switchingStore, status]
  );

  const activeProduct = useMemo(
    () => products.find((p) => p.doc_id === docId),
    [products, docId]
  );

  const activeStoreMeta = useMemo(
    () => status?.store?.items.find((s) => s.id === status.store?.active),
    [status]
  );

  /* ------------------------------------------------------------ 加载中 */
  if (!status && !bootError) {
    return (
      <div className="relative z-10 flex h-full flex-col items-center justify-center gap-5">
        <div className="app-icon flex h-16 w-16 items-center justify-center rounded-[19px]">
          <Layers size={30} className="text-white" strokeWidth={2} />
        </div>
        <div className="text-center">
          <p className="text-[15px] font-semibold tracking-tight text-[var(--ink)]">
            正在加载本地模型与向量库
          </p>
          <p className="mt-1.5 flex items-center justify-center gap-1.5 text-[12.5px] text-[var(--ink-faint)]">
            <Loader2 size={12} className="animate-spin" />
            首次启动约 20~30 秒，之后提问无需等待
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="relative z-10 flex h-full overflow-hidden">
      {/* 桌面侧栏：Finder 风格毛玻璃 Source List */}
      <aside className="hidden w-[276px] shrink-0 p-3 pr-0 lg:block">
        <div className="sidebar-glass h-full overflow-hidden rounded-[24px]">
          <Sidebar
            convs={convs}
            cid={cid}
            onSelect={openConv}
            onNew={newChat}
            onDelete={removeChat}
            stats={status?.stats}
          />
        </div>
      </aside>

      {/* 移动端毛玻璃抽屉 */}
      <AnimatePresence>
        {drawer && (
          <motion.div
            key="mobile-drawer"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="fixed inset-0 z-40 lg:hidden"
          >
            <div
              className="absolute inset-0 bg-black/30 backdrop-blur-md"
              onClick={() => setDrawer(false)}
            />
            <motion.div
              initial={{ x: -320, opacity: 0.6 }}
              animate={{ x: 0, opacity: 1 }}
              exit={{ x: -320, opacity: 0 }}
              transition={SPRING_SNAPPY}
              className="sidebar-glass absolute bottom-3 left-3 top-3 w-[288px] overflow-hidden rounded-[24px]"
              data-testid="drawer"
            >
              <Sidebar
                convs={convs}
                cid={cid}
                onSelect={openConv}
                onNew={newChat}
                onDelete={removeChat}
                stats={status?.stats}
                onClose={() => setDrawer(false)}
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* 主区 */}
      <main className="flex min-w-0 flex-1 flex-col">
        {/* 顶部工具栏：macOS 悬浮毛玻璃胶囊控件 */}
        <header className="relative z-20 shrink-0 px-3 pb-2 pt-3 lg:px-6 lg:pt-6">
          <div className="flex flex-wrap items-center gap-2">
            <button
              className="icon-btn h-9 w-9 shrink-0 bg-[var(--glass)] lg:hidden"
              onClick={() => setDrawer(true)}
              aria-label="打开侧栏"
            >
              <Menu size={17} />
            </button>

            {/* 向量库选择胶囊 */}
            {status?.store &&
              status.store.items.filter((s) => s.built).length > 0 && (
                <Tip
                  side="bottom"
                  label={activeStoreMeta?.strategy_desc || "切换向量库"}
                >
                  <div
                    className={cn(
                      "toolbar-pill group relative flex h-9 items-center rounded-full transition-all duration-200 hover:brightness-[1.02]",
                      switchingStore && "opacity-80"
                    )}
                    title={
                      activeStoreMeta?.strategy_desc || "切换向量库"
                    }
                  >
                    <Database
                      size={13}
                      className="pointer-events-none ml-3 shrink-0 text-[var(--accent)]"
                    />
                    <select
                      value={status.store.active}
                      onChange={(e) => changeStore(e.target.value)}
                      disabled={switchingStore}
                      data-testid="store-select"
                      aria-label="向量库选择"
                      className="select-clean h-full max-w-[136px] truncate pl-2 pr-7 text-[12px] font-semibold tracking-tight text-[var(--ink)] disabled:opacity-50 sm:max-w-[180px]"
                    >
                      {status.store.items
                        .filter((s) => s.built)
                        .map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.id}
                            {s.is_default ? "（默认）" : ""}
                          </option>
                        ))}
                    </select>
                    {switchingStore ? (
                      <Loader2
                        size={12}
                        className="pointer-events-none absolute right-2.5 animate-spin text-[var(--accent)]"
                      />
                    ) : (
                      <ChevronDown
                        size={12}
                        className="pointer-events-none absolute right-2.5 text-[var(--ink-faint)]"
                      />
                    )}
                  </div>
                </Tip>
              )}

            {/* 产品范围选择胶囊 */}
            <div className="toolbar-pill relative flex h-9 items-center rounded-full">
              <Layers
                size={12.5}
                className="pointer-events-none ml-3 shrink-0 text-[var(--ink-mute)]"
              />
              <select
                value={docId}
                onChange={(e) => setDocId(e.target.value)}
                data-testid="product-select"
                aria-label="产品范围选择"
                className="select-clean h-full max-w-[156px] truncate pl-2 pr-7 text-[12px] font-medium tracking-tight text-[var(--ink-soft)] sm:max-w-[220px]"
              >
                <option value="">全部产品（跨手册检索）</option>
                {products.map((p) => (
                  <option key={p.doc_id} value={p.doc_id}>
                    {p.label}
                  </option>
                ))}
              </select>
              <ChevronDown
                size={12}
                className="pointer-events-none absolute right-2.5 text-[var(--ink-faint)]"
              />
            </div>

            {activeProduct && (
              <Badge tone="accent" className="hidden xl:inline-flex">
                {activeProduct.category || activeProduct.brand}
              </Badge>
            )}

            <div className="ml-auto flex items-center gap-2">
              <Tip
                label={
                  status?.ready
                    ? `模型已就绪${activeStoreMeta ? ` · 当前库 ${activeStoreMeta.chunks ?? "-"} 片段` : ""}`
                    : "服务离线"
                }
              >
                <div className="toolbar-pill flex h-9 items-center gap-2 rounded-full px-3 text-[11.5px] font-medium text-[var(--ink-mute)]">
                  {status?.ready ? (
                    <Wifi size={12} className="text-emerald-500" />
                  ) : (
                    <WifiOff size={12} className="text-amber-500" />
                  )}
                  <span className="hidden sm:inline">
                    {(status?.model || "加载中").replace(/^ollama:/, "")}
                  </span>
                  <span
                    data-testid="status-dot"
                    data-ready={status?.ready ? "1" : "0"}
                    className={cn(
                      "h-1.5 w-1.5 rounded-full",
                      status?.ready
                        ? "bg-emerald-500 shadow-[0_0_0_3px_rgba(16,185,129,0.15)]"
                        : "bg-amber-500"
                    )}
                  />
                </div>
              </Tip>

              <Tip label={theme === "dark" ? "切换为浅色外观" : "切换为深色外观"}>
                <button
                  className="toolbar-pill icon-btn h-9 w-9"
                  onClick={() =>
                    setTheme(theme === "dark" ? "light" : "dark")
                  }
                  aria-label="切换主题"
                >
                  {theme === "dark" ? <Sun size={15} /> : <Moon size={15} />}
                </button>
              </Tip>
            </div>
          </div>

          {/* 当前库副标题信息（提供上下文而不喧宾夺主） */}
          {turns.length > 0 && activeStoreMeta && (
            <div className="mt-2 hidden items-center gap-1.5 pl-1 text-[11px] text-[var(--ink-faint)] lg:flex">
              <SlidersHorizontal size={10} />
              检索知识库：{activeStoreMeta.label}
              <span className="text-[var(--ink-faint)]/60">·</span>
              {activeStoreMeta.chunks ?? "-"} 片段
              {activeProduct ? ` · 限定产品：${activeProduct.label}` : " · 全部 16 份手册"}
            </div>
          )}
        </header>

        {bootError && (
          <div className="mx-3 mb-2 flex items-start gap-2 rounded-[16px] border border-amber-500/25 bg-amber-500/10 px-3.5 py-2.5 text-[12.5px] text-amber-700 backdrop-blur-xl dark:text-amber-300 lg:mx-6">
            <AlertCircle size={15} className="mt-0.5 shrink-0" />
            <span>
              无法连接后端：{bootError}。请确认已用{" "}
              <code className="mx-1 rounded bg-black/5 px-1 py-0.5 font-mono text-[11px] dark:bg-white/10">
                uvicorn api.server:app
              </code>{" "}
              启动服务。
            </span>
          </div>
        )}

        {/* 切库提示横幅：Apple 毛玻璃胶囊通知，可手动关闭 */}
        <div className="pointer-events-none px-3 lg:px-6">
          <div className="mx-auto max-w-[820px]">
            <AnimatePresence initial={false}>
              {storeError && (
                <motion.div
                  key="store-error-banner"
                  initial={{ opacity: 0, y: -10, scale: 0.99 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: -8, scale: 0.99 }}
                  transition={SPRING_SOFT}
                  data-testid="store-error"
                  className="pointer-events-auto mb-2 flex items-start gap-2.5 rounded-[18px] border border-red-500/20 bg-red-500/[0.08] px-4 py-2.5 text-[12.5px] text-red-600 shadow-sm backdrop-blur-2xl dark:text-red-400"
                >
                  <AlertCircle size={15} className="mt-0.5 shrink-0" />
                  <span className="flex-1">向量库切换失败：{storeError}</span>
                  <button
                    onClick={() => setStoreError("")}
                    className="icon-btn h-5 w-5 text-red-500/70 hover:text-red-600"
                    aria-label="关闭错误提示"
                  >
                    <X size={13} />
                  </button>
                </motion.div>
              )}
            </AnimatePresence>

            <AnimatePresence initial={false}>
              {storeNotice && (
                <motion.div
                  key="store-notice-banner"
                  initial={{ opacity: 0, y: -10, scale: 0.99 }}
                  animate={{ opacity: 1, y: 0, scale: 1 }}
                  exit={{ opacity: 0, y: -8, scale: 0.99 }}
                  transition={SPRING_SOFT}
                  data-testid="store-notice"
                  className="pointer-events-auto mb-2 flex items-start gap-2.5 rounded-[18px] border border-emerald-500/20 bg-emerald-500/[0.08] px-4 py-2.5 text-[12.5px] leading-relaxed text-emerald-700 shadow-sm backdrop-blur-2xl dark:text-emerald-300"
                >
                  <CheckCircle2 size={15} className="mt-0.5 shrink-0 text-emerald-500" />
                  <span className="flex-1">{storeNotice}</span>
                  <button
                    onClick={() => setStoreNotice("")}
                    className="icon-btn h-5 w-5 text-emerald-600/70 hover:text-emerald-700 dark:text-emerald-300/70"
                    aria-label="关闭提示"
                  >
                    <X size={13} />
                  </button>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>

        {/* 消息流 */}
        <div
          ref={feedRef}
          className="flex-1 overflow-y-auto overscroll-contain scroll-smooth"
        >
          <div className="mx-auto w-full max-w-[820px] px-4 pb-8 pt-2 lg:px-6">
            {turns.length === 0 ? (
              <EmptyState
                onPick={send}
                model={status?.model}
                ready={!!status?.ready}
              />
            ) : (
              <div className="space-y-9 pt-2">
                {turns.map((t, i) => (
                  <TurnView
                    key={`${cid}-${i}`}
                    turn={t}
                    index={i}
                    model={status?.model}
                    onZoom={(src, caption) => setZoom({ src, caption })}
                  />
                ))}
              </div>
            )}
          </div>
        </div>

        {/* 底部悬浮输入区：毛玻璃渐隐过渡，消除生硬分割 */}
        <div className="relative shrink-0 px-3 pb-3 pt-2 lg:px-6 lg:pb-5">
          <div
            className="pointer-events-none absolute inset-x-0 -top-8 h-8 bg-gradient-to-t from-[var(--bg)] to-transparent"
            aria-hidden
          />
          <div className="mx-auto w-full max-w-[820px]">
            <Composer onSend={send} pending={pending} disabled={!status?.ready} />
          </div>
        </div>
      </main>

      <Lightbox
        open={!!zoom}
        src={zoom?.src ?? ""}
        caption={zoom?.caption}
        onClose={() => setZoom(null)}
      />
    </div>
  );
}
