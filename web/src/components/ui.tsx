import * as React from "react";
import * as DialogPrimitive from "@radix-ui/react-dialog";
import * as TooltipPrimitive from "@radix-ui/react-tooltip";
import { AnimatePresence, motion } from "framer-motion";
import { cva, type VariantProps } from "class-variance-authority";
import { X } from "lucide-react";
import { cn } from "../lib/utils";

export const SPRING_SOFT = {
  type: "spring",
  stiffness: 360,
  damping: 32,
  mass: 0.9,
} as const;

export const SPRING_SNAPPY = {
  type: "spring",
  stiffness: 480,
  damping: 34,
  mass: 0.8,
} as const;

/* ---------------------------------------------------------------- Button */
const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-full text-[13px] font-medium transition-all duration-300 ease-apple focus-visible:outline-none focus-visible:ring-4 focus-visible:ring-[var(--accent-ring)] disabled:pointer-events-none disabled:opacity-40 active:scale-[0.97]",
  {
    variants: {
      variant: {
        primary:
          "bg-[var(--ink)] text-[var(--bg)] shadow-[0_1px_2px_rgba(0,0,0,0.18)] hover:opacity-90",
        accent:
          "bg-[var(--accent)] text-white shadow-[0_2px_8px_-2px_rgba(0,113,227,0.45)] hover:brightness-105",
        ghost: "text-[var(--ink-soft)] hover:bg-[var(--hover)]",
        outline:
          "border border-[var(--hair)] bg-[var(--glass-strong)] text-[var(--ink-soft)] shadow-sm hover:bg-[var(--hover)]",
        subtle:
          "bg-[var(--hover)] text-[var(--ink-soft)] hover:bg-[var(--hair)]",
      },
      size: {
        sm: "h-8 px-3",
        md: "h-9 px-4",
        lg: "h-11 px-6 text-[14px]",
        icon: "h-9 w-9",
      },
    },
    defaultVariants: { variant: "subtle", size: "md" },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {}

export const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size }), className)}
      {...props}
    />
  )
);
Button.displayName = "Button";

/* ---------------------------------------------------------------- Tooltip */
export function Tip({
  label,
  children,
  side = "bottom",
}: {
  label: string;
  children: React.ReactNode;
  side?: "top" | "bottom" | "left" | "right";
}) {
  return (
    <TooltipPrimitive.Provider delayDuration={240}>
      <TooltipPrimitive.Root>
        <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
        <TooltipPrimitive.Portal>
          <TooltipPrimitive.Content
            side={side}
            sideOffset={8}
            className="z-[70] select-none rounded-xl bg-[rgba(28,28,30,0.88)] px-2.5 py-1.5 text-[11.5px] font-medium tracking-tight text-white shadow-xl backdrop-blur-xl data-[state=delayed-open]:animate-rise"
          >
            {label}
            <TooltipPrimitive.Arrow className="fill-[rgba(28,28,30,0.88)]" />
          </TooltipPrimitive.Content>
        </TooltipPrimitive.Portal>
      </TooltipPrimitive.Root>
    </TooltipPrimitive.Provider>
  );
}

/* ---------------------------------------------------------------- Lightbox */
export function Lightbox({
  open,
  src,
  caption,
  onClose,
}: {
  open: boolean;
  src: string;
  caption?: string;
  onClose: () => void;
}) {
  return (
    <DialogPrimitive.Root open={open} onOpenChange={(v) => !v && onClose()}>
      <AnimatePresence>
        {open && (
          <DialogPrimitive.Portal forceMount>
            <DialogPrimitive.Overlay asChild forceMount>
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                transition={{ duration: 0.24 }}
                className="fixed inset-0 z-50 bg-black/60 backdrop-blur-xl"
              />
            </DialogPrimitive.Overlay>
            <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center p-4 sm:p-8">
              <DialogPrimitive.Content
                forceMount
                asChild
                aria-describedby={undefined}
              >
                <motion.div
                  initial={{ opacity: 0, scale: 0.94, y: 14 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.96, y: 8 }}
                  transition={SPRING_SOFT}
                  className="pointer-events-auto max-h-[88vh] w-full max-w-[1020px] overflow-hidden rounded-[28px] border border-white/10 bg-[rgba(28,28,30,0.88)] p-3 shadow-lift outline-none backdrop-blur-2xl"
                >
                  <DialogPrimitive.Title className="sr-only">
                    手册原页
                  </DialogPrimitive.Title>
                  <div className="mb-2 flex items-center justify-between px-1.5 pt-0.5">
                    <span className="truncate pl-1 text-[12.5px] font-medium text-white/80">
                      {caption || "手册原页"}
                    </span>
                    <button
                      onClick={onClose}
                      className="flex h-8 w-8 items-center justify-center rounded-full bg-white/12 text-white transition-colors hover:bg-white/22"
                      aria-label="关闭"
                    >
                      <X size={15} />
                    </button>
                  </div>
                  <div className="flex max-h-[78vh] items-center justify-center overflow-auto rounded-[20px] bg-[#f5f5f7] p-2">
                    <img
                      src={src}
                      alt={caption || "手册原页"}
                      className="max-h-[75vh] w-auto rounded-xl bg-white object-contain"
                    />
                  </div>
                </motion.div>
              </DialogPrimitive.Content>
            </div>
          </DialogPrimitive.Portal>
        )}
      </AnimatePresence>
    </DialogPrimitive.Root>
  );
}

/* ---------------------------------------------------------------- Badge */
export function Badge({
  children,
  tone = "neutral",
  className,
}: {
  children: React.ReactNode;
  tone?: "neutral" | "accent" | "warn" | "ok";
  className?: string;
}) {
  const tones: Record<string, string> = {
    neutral: "bg-[var(--hover)] text-[var(--ink-mute)]",
    accent: "bg-[var(--accent-soft)] text-[var(--accent)]",
    warn: "bg-amber-500/12 text-amber-600 dark:text-amber-400",
    ok: "bg-emerald-500/12 text-emerald-600 dark:text-emerald-400",
  };
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2.5 py-[4px] text-[11px] font-medium leading-none tracking-tight",
        tones[tone],
        className
      )}
    >
      {children}
    </span>
  );
}
