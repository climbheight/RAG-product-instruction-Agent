import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { ArrowUp, Loader2, Lock } from "lucide-react";
import { cn } from "../lib/utils";
import { SPRING_SNAPPY } from "./ui";

const MAX = 500;

export function Composer({
  onSend,
  pending,
  disabled,
}: {
  onSend: (q: string) => void;
  pending: boolean;
  disabled?: boolean;
}) {
  const [value, setValue] = useState("");
  const ref = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`;
  }, [value]);

  const submit = () => {
    const q = value.trim();
    if (!q || pending || disabled) return;
    onSend(q);
    setValue("");
  };

  const canSend = value.trim().length > 0 && !pending && !disabled;

  return (
    <div className="w-full">
      <div
        className={cn(
          "composer-shell flex items-end gap-2 rounded-[28px] p-2 pl-5",
          pending && "opacity-95"
        )}
      >
        <textarea
          ref={ref}
          value={value}
          data-testid="composer-input"
          rows={1}
          maxLength={MAX}
          placeholder="问问手册里的操作、参数或排障方法…"
          onChange={(e) => setValue(e.target.value)}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              submit();
            }
          }}
          className="max-h-[148px] min-h-[40px] flex-1 resize-none bg-transparent py-2 text-[15.5px] leading-[1.6] tracking-tight text-[var(--ink)] placeholder:text-[var(--ink-faint)] focus:outline-none"
        />

        <div className="flex items-center gap-2 pb-0.5">
          {value.length > MAX * 0.8 && (
            <span className="text-[11px] tabular-nums text-[var(--ink-faint)]">
              {value.length}/{MAX}
            </span>
          )}
          <motion.button
            whileTap={{ scale: 0.88 }}
            transition={SPRING_SNAPPY}
            onClick={submit}
            disabled={!canSend}
            data-testid="send-btn"
            aria-label="发送"
            className={cn(
              "flex h-10 w-10 shrink-0 items-center justify-center rounded-full transition-colors duration-300 ease-apple",
              canSend || pending
                ? "bg-[var(--accent)] text-white shadow-[0_2px_10px_-2px_rgba(0,113,227,0.5),inset_0_0.5px_0_rgba(255,255,255,0.3)] hover:brightness-105"
                : "bg-[var(--hover)] text-[var(--ink-faint)]"
            )}
          >
            {pending ? (
              <Loader2 size={17} className="animate-spin" />
            ) : (
              <ArrowUp size={19} strokeWidth={2.5} />
            )}
          </motion.button>
        </div>
      </div>

      <p className="mt-2.5 flex items-center justify-center gap-1.5 text-[11px] font-medium text-[var(--ink-faint)]">
        <Lock size={10} />
        本机推理，数据不上云 · Enter 发送，Shift + Enter 换行 · 关键操作请核对原页
      </p>
    </div>
  );
}
