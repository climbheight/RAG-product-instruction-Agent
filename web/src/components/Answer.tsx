import { useMemo } from "react";
import { BookOpen, Sparkles } from "lucide-react";
import type { Ref } from "../lib/api";

/**
 * 答案渲染：只处理 **加粗**、[n] 引用、换行，纯 React 节点渲染避免 HTML 注入。
 */
function inline(
  text: string,
  refs: Ref[],
  onCite: (n: number) => void,
  activeN: number | null
) {
  const parts = text.split(/(\*\*[^*\n]+\*\*|\[\d{1,2}\])/g);
  return parts.map((p, i) => {
    if (!p) return null;
    const bold = /^\*\*[^*\n]+\*\*$/.exec(p);
    if (bold) {
      return <strong key={i}>{p.slice(2, -2)}</strong>;
    }
    const cite = /^\[(\d{1,2})\]$/.exec(p);
    if (cite) {
      const n = Number(cite[1]);
      const exists = refs.some((r) => r.n === n);
      if (!exists) return <span key={i}>{p}</span>;
      return (
        <button
          key={i}
          className="cite"
          data-on={activeN === n}
          data-testid={`cite-${n}`}
          onClick={() => onCite(n)}
          title="查看手册原文"
        >
          {n}
        </button>
      );
    }
    return <span key={i}>{p}</span>;
  });
}

export function AnswerBody({
  text,
  refs,
  onCite,
  activeN,
}: {
  text: string;
  refs: Ref[];
  onCite: (n: number) => void;
  activeN: number | null;
}) {
  const nodes = useMemo(
    () => inline(text, refs, onCite, activeN),
    [text, refs, activeN, onCite]
  );
  return <div className="answer">{nodes}</div>;
}

export function BrandRow({ model }: { model?: string }) {
  return (
    <div className="mb-2.5 flex items-center gap-2.5">
      <span className="flex h-7 w-7 items-center justify-center rounded-[10px] bg-[var(--accent-soft)] text-[var(--accent)] ring-[0.5px] ring-[var(--accent-ring)]">
        <BookOpen size={14.5} strokeWidth={2.1} />
      </span>
      <span className="text-[13px] font-semibold tracking-tight text-[var(--ink)]">
        手册助手
      </span>
      {model && (
        <span className="flex items-center gap-1 rounded-full bg-[var(--hover)] px-2 py-0.5 text-[10.5px] font-medium text-[var(--ink-faint)]">
          <Sparkles size={10} />
          {model.replace(/^ollama:/, "")}
        </span>
      )}
    </div>
  );
}

export function PendingLine({ elapsed }: { elapsed?: number }) {
  return (
    <div className="rounded-[22px] border border-[var(--hair)] bg-[var(--glass)] p-4 backdrop-blur-xl">
      <div className="flex items-center gap-2.5 text-[13px] font-medium text-[var(--ink-soft)]">
        <span className="relative flex h-2.5 w-2.5">
          <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[var(--accent)] opacity-50" />
          <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-[var(--accent)]" />
        </span>
        正在翻阅手册，核对原文依据…
        {elapsed ? ` · ${(elapsed / 1000).toFixed(0)}s` : ""}
      </div>
      <div className="mt-3 space-y-2.5">
        <div className="shimmer h-3 w-[86%] rounded-full" />
        <div className="shimmer h-3 w-[68%] rounded-full" />
        <div className="shimmer h-3 w-[76%] rounded-full" />
      </div>
    </div>
  );
}
