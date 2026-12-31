import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { FileText, Maximize2, ScanText } from "lucide-react";
import { api, type Ref } from "../lib/api";
import { cn, fmtScore } from "../lib/utils";
import { Badge, SPRING_SOFT, Tip } from "./ui";

/**
 * 引用核对面板：左侧原页图 + 右侧原文摘录与页码胶囊切换。
 * 保留 ref-panel-{n} / ref-pill-{n} 测试锚点。
 */
export function RefPanel({
  refs,
  activeN,
  onSelect,
  onZoom,
}: {
  refs: Ref[];
  activeN: number;
  onSelect: (n: number) => void;
  onZoom: (src: string, caption: string) => void;
}) {
  const active = refs.find((r) => r.n === activeN) ?? refs[0];
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);
  const src = active ? api.pageUrl(active.doc_id, active.page) : "";

  useEffect(() => {
    setLoaded(false);
    setFailed(false);
  }, [src]);

  if (!active) return null;

  return (
    <div
      className="mt-3 overflow-hidden rounded-[22px] border border-[var(--hair)] bg-[var(--glass-strong)] shadow-glass backdrop-blur-2xl"
      data-testid={`ref-panel-${active.n}`}
    >
      <div className="flex flex-col gap-0 sm:flex-row">
        <div className="relative w-full shrink-0 bg-[#f2f3f5] dark:bg-[#141418] sm:w-[44%]">
          <div className="flex h-[280px] items-center justify-center overflow-hidden p-2.5 sm:h-[320px]">
            {!loaded && !failed && <div className="shimmer absolute inset-0" aria-hidden />}
            {failed ? (
              <div className="flex flex-col items-center justify-center gap-2 p-6 text-center">
                <ScanText size={22} className="text-[var(--ink-faint)]" />
                <p className="text-[12px] leading-relaxed text-[var(--ink-mute)]">
                  原页图暂不可用
                  <br />
                  <span className="text-[var(--ink-faint)]">（本地缺少该 PDF）</span>
                </p>
              </div>
            ) : (
              <AnimatePresence mode="wait">
                <motion.img
                  key={src}
                  src={src}
                  alt={`${active.book} 第 ${active.page} 页`}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: loaded ? 1 : 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.25 }}
                  onLoad={() => setLoaded(true)}
                  onError={() => {
                    setLoaded(true);
                    setFailed(true);
                  }}
                  className="max-h-full max-w-full cursor-zoom-in rounded-[10px] bg-white object-contain shadow-[0_2px_16px_-4px_rgba(0,0,0,0.18)]"
                  onClick={() =>
                    onZoom(src, `${active.book} · 第 ${active.page} 页`)
                  }
                />
              </AnimatePresence>
            )}
          </div>
          {loaded && !failed && (
            <Tip label="放大查看原页" side="left">
              <button
                onClick={() =>
                  onZoom(src, `${active.book} · 第 ${active.page} 页`)
                }
                className="icon-btn absolute right-3 top-3 h-8 w-8 bg-[var(--glass-strong)] shadow-glass"
                aria-label="放大查看原页"
              >
                <Maximize2 size={13} />
              </button>
            </Tip>
          )}
        </div>

        <div className="flex min-w-0 flex-1 flex-col p-4">
          <div className="mb-1.5 flex items-center gap-2">
            <FileText size={13.5} className="shrink-0 text-[var(--accent)]" />
            <span className="truncate text-[13.5px] font-semibold tracking-tight text-[var(--ink)]">
              {active.book}
            </span>
            <Badge tone="accent" className="ml-auto shrink-0">
              相似度 {fmtScore(active.score)}
            </Badge>
          </div>

          {active.section && (
            <p className="mb-2.5 truncate text-[11.5px] text-[var(--ink-faint)]">
              {active.section}
            </p>
          )}

          <div className="mb-3 flex flex-wrap gap-1.5">
            {refs.map((r) => (
              <button
                key={r.n}
                onClick={() => onSelect(r.n)}
                data-testid={`ref-pill-${r.n}`}
                className={cn(
                  "rounded-full px-2.5 py-1 text-[11px] font-medium transition-all duration-200 ease-apple",
                  r.n === active.n
                    ? "bg-[var(--accent)] text-white shadow-sm"
                    : "bg-[var(--hover)] text-[var(--ink-mute)] hover:bg-[var(--hair)] hover:text-[var(--ink)]"
                )}
              >
                {r.n} · P{r.page}
              </button>
            ))}
          </div>

          <motion.div
            key={active.id}
            initial={{ opacity: 0, y: 4 }}
            animate={{ opacity: 1, y: 0 }}
            transition={SPRING_SOFT}
            className="excerpt flex-1 rounded-[14px] bg-[var(--hover)] p-3"
          >
            {active.text}
          </motion.div>

          <div className="mt-2.5 flex items-center justify-between text-[11px] text-[var(--ink-faint)]">
            <span>
              PDF 第 {active.page}
              {active.page_end > active.page ? `–${active.page_end}` : ""} 页
            </span>
            <span>点击左侧原图可放大核对</span>
          </div>
        </div>
      </div>
    </div>
  );
}
