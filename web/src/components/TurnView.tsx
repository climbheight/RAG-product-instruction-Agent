import { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  ChevronDown,
  Clock,
  Database,
  Layers,
  Maximize2,
  TriangleAlert,
} from "lucide-react";
import type { Turn } from "../lib/api";
import { cn } from "../lib/utils";
import { AnswerBody, BrandRow, PendingLine } from "./Answer";
import { RefPanel } from "./RefPanel";
import { Badge, SPRING_SOFT, SPRING_SNAPPY } from "./ui";

export function TurnView({
  turn,
  index,
  model,
  onZoom,
}: {
  turn: Turn;
  index: number;
  model?: string;
  onZoom: (src: string, caption: string) => void;
}) {
  const [activeN, setActiveN] = useState<number | null>(null);
  const [showTrace, setShowTrace] = useState(false);
  const memory = turn.memory;

  const toggleCite = (n: number) => setActiveN((cur) => (cur === n ? null : n));

  return (
    <motion.div
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={SPRING_SOFT}
      data-testid={`turn-${index}`}
    >
      {/* 用户提问：iMessage 蓝渐变气泡 */}
      <div className="flex justify-end">
        <div className="user-bubble max-w-[82%] whitespace-pre-wrap rounded-[22px] rounded-br-[7px] px-[18px] py-2.5 text-[15px] font-medium leading-[1.6] tracking-tight text-white sm:max-w-[76%]">
          {turn.q}
        </div>
      </div>

      {/* 助手回答 */}
      <div className="mt-5 pl-0 sm:pl-1">
        <BrandRow model={model} />
        {turn.pending ? (
          <PendingLine />
        ) : (
          <>
            <div className="rounded-[22px] border border-[var(--hair)] bg-[var(--glass)] px-5 py-4 shadow-[0_0.5px_1px_rgba(0,0,0,0.03),0_8px_28px_-20px_rgba(0,0,0,0.12)] backdrop-blur-xl">
              <AnswerBody
                text={turn.answer}
                refs={turn.refs}
                onCite={toggleCite}
                activeN={activeN}
              />
            </div>

            {turn.refs.length > 0 && !/\[\d{1,2}\]/.test(turn.answer) && (
              <div className="mt-3 flex flex-wrap items-center gap-1.5">
                <span className="mr-0.5 text-[11.5px] font-medium text-[var(--ink-faint)]">
                  参考页码
                </span>
                {turn.refs.map((r) => (
                  <button
                    key={r.n}
                    onClick={() => setActiveN(activeN === r.n ? null : r.n)}
                    data-testid={`refc-${r.n}`}
                    className={cn(
                      "rounded-full px-2.5 py-1 text-[11.5px] font-medium transition-all duration-200 ease-apple",
                      activeN === r.n
                        ? "bg-[var(--accent)] text-white shadow-sm"
                        : "bg-[var(--hover)] text-[var(--ink-mute)] hover:bg-[var(--hair)] hover:text-[var(--ink)]"
                    )}
                  >
                    {r.n} · 第 {r.page} 页
                  </button>
                ))}
              </div>
            )}

            {/* 手册插图卡片 */}
            {turn.figures.length > 0 && (
              <div className="mt-3.5 flex gap-2.5 overflow-x-auto pb-1.5 pt-0.5">
                {turn.figures.map((f) => (
                  <motion.button
                    key={f.id || f.url}
                    whileHover={{ y: -3, scale: 1.02 }}
                    whileTap={{ scale: 0.98 }}
                    transition={SPRING_SNAPPY}
                    onClick={() =>
                      onZoom(f.url, `${f.doc_title} · 第 ${f.page} 页`)
                    }
                    className="group relative h-[108px] w-[144px] shrink-0 overflow-hidden rounded-[16px] border border-[var(--hair)] bg-white shadow-[0_2px_8px_-4px_rgba(0,0,0,0.12)]"
                    title={f.caption || "手册插图"}
                  >
                    <img
                      src={f.url}
                      alt={f.caption || "手册插图"}
                      loading="lazy"
                      className="h-full w-full object-contain p-1.5"
                    />
                    <span className="absolute bottom-1.5 right-1.5 rounded-full bg-black/55 px-2 py-0.5 text-[10px] font-medium text-white backdrop-blur-md">
                      p.{f.page}
                    </span>
                    <span className="absolute left-1.5 top-1.5 flex h-6 w-6 items-center justify-center rounded-full bg-black/0 text-white opacity-0 backdrop-blur-md transition-all duration-200 group-hover:bg-black/45 group-hover:opacity-100">
                      <Maximize2 size={11} />
                    </span>
                  </motion.button>
                ))}
              </div>
            )}

            <AnimatePresence initial={false}>
              {activeN !== null && turn.refs.length > 0 && (
                <motion.div
                  key="ref-panel-wrap"
                  initial={{ opacity: 0, height: 0, y: -8 }}
                  animate={{ opacity: 1, height: "auto", y: 0 }}
                  exit={{ opacity: 0, height: 0, y: -8 }}
                  transition={SPRING_SOFT}
                  className="overflow-hidden"
                >
                  <RefPanel
                    refs={turn.refs}
                    activeN={activeN}
                    onSelect={setActiveN}
                    onZoom={onZoom}
                  />
                </motion.div>
              )}
            </AnimatePresence>

            {/* 元信息页脚 */}
            <div className="mt-2.5 flex flex-wrap items-center gap-2 pl-1">
              {turn.elapsed ? (
                <span className="flex items-center gap-1 text-[11px] tabular-nums text-[var(--ink-faint)]">
                  <Clock size={11} />
                  {(turn.elapsed / 1000).toFixed(1)}s
                </span>
              ) : null}
              {memory?.compressed_now ? (
                <Badge tone="accent">
                  <Database size={10} />
                  已把 {memory.compressed_now} 轮压成摘要
                </Badge>
              ) : memory?.summary_used ? (
                <Badge tone="neutral">
                  <Database size={10} />
                  接续 {memory.covered_turns ?? 0} 轮摘要
                </Badge>
              ) : null}
              {memory?.degraded ? (
                <Badge tone="warn">
                  <TriangleAlert size={10} />
                  上下文降级压缩
                </Badge>
              ) : null}
              {turn.error ? (
                turn.error_code === "CITATION_CHECK_FAILED" ? (
                  <Badge tone="neutral">已改用原文摘录</Badge>
                ) : turn.answer ? (
                  <Badge tone="warn">降级作答</Badge>
                ) : (
                  <Badge tone="warn">本次未作答</Badge>
                )
              ) : null}

              {turn.trace.length > 0 && (
                <button
                  onClick={() => setShowTrace((v) => !v)}
                  className="ml-auto flex items-center gap-1 rounded-full px-2 py-1 text-[11px] font-medium text-[var(--ink-faint)] transition-colors hover:bg-[var(--hover)] hover:text-[var(--ink-soft)]"
                >
                  <Layers size={11} />
                  检索过程
                  <ChevronDown
                    size={11}
                    className={cn(
                      "transition-transform duration-300 ease-apple",
                      showTrace && "rotate-180"
                    )}
                  />
                </button>
              )}
            </div>

            <AnimatePresence initial={false}>
              {showTrace && (
                <motion.div
                  initial={{ opacity: 0, height: 0 }}
                  animate={{ opacity: 1, height: "auto" }}
                  exit={{ opacity: 0, height: 0 }}
                  transition={SPRING_SOFT}
                  className="overflow-hidden"
                >
                  <div className="mt-2 space-y-1 rounded-[16px] border border-[var(--hair)] bg-[var(--hover)] px-3.5 py-3 font-mono text-[11px] leading-relaxed text-[var(--ink-mute)]">
                    {turn.trace.map((line, i) => (
                      <div key={i}>{line}</div>
                    ))}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </>
        )}
      </div>
    </motion.div>
  );
}
