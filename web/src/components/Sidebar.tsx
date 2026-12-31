import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { BookOpen, MessageSquare, Plus, Trash2, X } from "lucide-react";
import type { Conversation } from "../lib/api";
import { cn, shortTime } from "../lib/utils";
import { SPRING_SNAPPY } from "./ui";

export function Sidebar({
  convs,
  cid,
  onSelect,
  onNew,
  onDelete,
  stats,
  onClose,
}: {
  convs: Conversation[];
  cid: string;
  onSelect: (id: string) => void;
  onNew: () => void;
  onDelete: (id: string) => void;
  stats?: { chunks?: number; figures?: number };
  onClose?: () => void;
}) {
  const [confirmId, setConfirmId] = useState<string | null>(null);

  return (
    <div className="flex h-full flex-col">
      {/* 品牌区：macOS 原生 App 风格 squircle 图标 */}
      <div className="flex items-center gap-[13px] px-4 pb-3 pt-3">
        <div className="app-icon flex h-9 w-9 shrink-0 items-center justify-center rounded-[11px]">
          <BookOpen size={18} className="text-white" strokeWidth={2.1} />
        </div>
        <div className="flex min-w-0 flex-1 flex-col justify-center gap-[4px]">
          <div className="truncate text-[14px] font-semibold leading-[18px] tracking-[-0.015em] text-[var(--ink)]">
            手册问答
          </div>
          <div className="truncate text-[11px] font-medium leading-[14px] tracking-[-0.005em] text-[var(--ink-mute)] tabular-nums">
            {stats?.chunks
              ? `${stats.chunks.toLocaleString()} 片段 · ${stats.figures ?? 0} 插图`
              : "本地知识库"}
          </div>
        </div>
        {onClose && (
          <button
            className="icon-btn h-8 w-8 lg:hidden"
            onClick={onClose}
            aria-label="关闭侧栏"
          >
            <X size={16} />
          </button>
        )}
      </div>

      <div className="px-4">
        <motion.button
          whileTap={{ scale: 0.975 }}
          transition={SPRING_SNAPPY}
          className="flex h-10 w-full items-center justify-start gap-2 rounded-[13px] bg-[var(--glass-strong)] px-3 text-[13px] font-medium text-[var(--ink)] shadow-[0_0.5px_0.5px_rgba(0,0,0,0.06),0_2px_8px_-4px_rgba(0,0,0,0.12)] ring-[0.5px] ring-[var(--hair)] transition-colors hover:bg-[var(--bubble)]"
          onClick={onNew}
          data-testid="new-chat"
        >
          <span className="flex h-5 w-5 items-center justify-center rounded-full bg-[var(--accent-soft)] text-[var(--accent)]">
            <Plus size={13} strokeWidth={2.6} />
          </span>
          新建对话
          <span className="ml-auto text-[10.5px] font-normal text-[var(--ink-faint)]">
            新会话
          </span>
        </motion.button>
      </div>

      <div className="mt-4 flex-1 overflow-y-auto px-2.5 pb-3">
        <p className="px-4 pb-2 text-[11px] font-semibold tracking-[0.02em] text-[var(--ink-faint)]">
          最近对话
        </p>
        {convs.length === 0 && (
          <p className="px-4 py-3 text-[12px] text-[var(--ink-faint)]">
            还没有会话，点击下方输入问题开始
          </p>
        )}
        <div className="space-y-0.5">
          {convs.map((c) => {
            const active = c.id === cid;
            return (
              <div
                key={c.id}
                className={cn(
                  "group relative mx-1.5 flex cursor-pointer items-center gap-2.5 rounded-[12px] px-2.5 py-2 transition-colors duration-200"
                )}
                onClick={() => onSelect(c.id)}
                data-testid={`conv-item-${c.id}`}
              >
                {active && (
                  <motion.span
                    layoutId="sidebar-active-pill"
                    transition={SPRING_SNAPPY}
                    className="absolute inset-0 rounded-[12px] bg-[var(--glass-strong)] shadow-[0_0.5px_1px_rgba(0,0,0,0.06),0_3px_12px_-6px_rgba(0,0,0,0.14)] ring-[0.5px] ring-[var(--hair)]"
                  />
                )}
                {!active && (
                  <span className="pointer-events-none absolute inset-0 rounded-[12px] opacity-0 transition-opacity duration-200 group-hover:bg-[var(--hover)] group-hover:opacity-100" />
                )}
                <MessageSquare
                  size={14}
                  className={cn(
                    "relative z-10 shrink-0 transition-colors",
                    active
                      ? "text-[var(--accent)]"
                      : "text-[var(--ink-faint)] group-hover:text-[var(--ink-mute)]"
                  )}
                />
                <span
                  className={cn(
                    "relative z-10 min-w-0 flex-1 truncate text-[12.5px] tracking-tight",
                    active
                      ? "font-semibold text-[var(--ink)]"
                      : "font-medium text-[var(--ink-soft)]"
                  )}
                >
                  {c.title || "新对话"}
                </span>

                {/* 时间默认显示，hover 时露出删除按钮 */}
                <span className="relative z-10 shrink-0 text-[10.5px] tabular-nums text-[var(--ink-faint)] group-hover:hidden">
                  {shortTime(c.updated_at)}
                </span>

                <button
                  className={cn(
                    "relative z-10 hidden h-6 items-center justify-center rounded-full transition-all",
                    confirmId === c.id
                      ? "bg-red-500 px-2 text-[10.5px] font-semibold text-white shadow-sm hover:bg-red-600"
                      : "w-6 text-[var(--ink-faint)] hover:bg-red-500/12 hover:text-red-500"
                  )}
                  onClick={(e) => {
                    e.stopPropagation();
                    if (confirmId === c.id) {
                      onDelete(c.id);
                      setConfirmId(null);
                    } else {
                      setConfirmId(c.id);
                    }
                  }}
                  onBlur={() => setConfirmId(null)}
                  aria-label={confirmId === c.id ? "确认删除会话" : "删除会话"}
                >
                  {confirmId === c.id ? "确认" : <Trash2 size={12.5} />}
                </button>
              </div>
            );
          })}
        </div>
      </div>

      <div className="border-t border-[var(--hair)] px-4 py-3">
        <p className="flex items-center gap-1.5 text-[11px] leading-relaxed text-[var(--ink-faint)]">
          <span className="h-1.5 w-1.5 rounded-full bg-emerald-500/80" />
          本地存储 · 自动接续上下文
        </p>
      </div>
    </div>
  );
}

export function DrawerAnimate({
  children,
  onBackdrop,
}: {
  children: React.ReactNode;
  onBackdrop: () => void;
}) {
  return (
    <AnimatePresence>
      <motion.div className="fixed inset-0 z-40 lg:hidden">
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.25 }}
          className="absolute inset-0 bg-black/30 backdrop-blur-md"
          onClick={onBackdrop}
        />
        <motion.div
          initial={{ x: -320, opacity: 0.5 }}
          animate={{ x: 0, opacity: 1 }}
          exit={{ x: -320, opacity: 0 }}
          transition={SPRING_SNAPPY}
          className="sidebar-glass absolute bottom-3 left-3 top-3 w-[292px] overflow-hidden rounded-[24px]"
          data-testid="drawer"
        >
          {children}
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
}
