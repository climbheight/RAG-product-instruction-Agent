import { motion } from "framer-motion";
import { ArrowUpRight, BookOpen, Cpu, HardDrive, ShieldCheck, Sparkles } from "lucide-react";
import { SPRING_SOFT } from "./ui";

const SAMPLES = [
  { tag: "石头扫地机 · 连不上网", q: "我家石头 G10S Pro 连不上家里的 WiFi，是不是不支持 5G 频段的路由器啊？" },
  { tag: "大疆麦克风 · 录音", q: "Mic 2 录人声有点爆音，我是调接收器增益还是调发射器增益？" },
  { tag: "美的电饭煲 · 预约", q: "明天早上想喝粥，电饭煲预约定时十几个小时会不会有异味？" },
  { tag: "3D 打印 · 文件名报错", q: "Ender3 V3 SE 插进 SD 卡识别不到切片文件，是不是文件名不能用中文？" },
];

export function EmptyState({
  onPick,
  model,
  ready,
}: {
  onPick: (q: string) => void;
  model?: string;
  ready: boolean;
}) {
  return (
    <div className="mx-auto flex max-w-[680px] flex-col items-center pt-10 text-center sm:pt-20">
      <motion.div
        initial={{ opacity: 0, scale: 0.85, y: 14 }}
        animate={{ opacity: 1, scale: 1, y: 0 }}
        transition={SPRING_SOFT}
        className="relative mb-7 flex h-[72px] w-[72px] items-center justify-center"
      >
        <div className="absolute inset-[-18px] rounded-full bg-gradient-to-tr from-[#0a84ff]/18 via-[#5e5ce6]/14 to-[#32d74b]/12 blur-2xl" />
        <div className="app-icon relative flex h-full w-full items-center justify-center rounded-[22px]">
          <BookOpen size={34} className="text-white" strokeWidth={1.9} />
        </div>
      </motion.div>

      <motion.h1
        initial={{ opacity: 0, y: 16 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ ...SPRING_SOFT, delay: 0.05 }}
        className="text-[32px] font-semibold leading-[1.15] tracking-[-0.032em] text-[var(--ink)] sm:text-[42px]"
      >
        手册里的答案，<span className="brand-gradient-text">一问便知。</span>
      </motion.h1>

      <motion.p
        initial={{ opacity: 0, y: 14 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ ...SPRING_SOFT, delay: 0.1 }}
        className="mt-3.5 max-w-[500px] text-[15px] leading-relaxed text-[var(--ink-mute)] sm:text-[16px]"
      >
        覆盖 16 份官方产品手册。直接用大白话提问，每条回答都附带原文页码、原页截图与插图。
      </motion.p>

      <div className="mt-10 grid w-full gap-3 sm:grid-cols-2">
        {SAMPLES.map((s, i) => (
          <motion.button
            key={s.q}
            initial={{ opacity: 0, y: 20, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            transition={{ ...SPRING_SOFT, delay: 0.14 + i * 0.055 }}
            whileHover={{ y: -3 }}
            whileTap={{ scale: 0.985 }}
            onClick={() => onPick(s.q)}
            className="group relative flex flex-col items-start gap-2 overflow-hidden rounded-[22px] border border-[var(--hair)] bg-[var(--glass)] p-4 text-left shadow-[0_0.5px_1px_rgba(0,0,0,0.04),0_10px_28px_-18px_rgba(0,0,0,0.14)] backdrop-blur-xl transition-shadow duration-300 hover:shadow-[0_1px_2px_rgba(0,0,0,0.05),0_20px_44px_-20px_rgba(0,113,227,0.22)]"
          >
            <span className="flex w-full items-center justify-between text-[11.5px] font-medium text-[var(--ink-faint)]">
              <span className="flex items-center gap-1.5">
                <Sparkles size={11.5} className="text-[var(--accent)]" />
                {s.tag}
              </span>
              <span className="flex h-6 w-6 items-center justify-center rounded-full bg-[var(--hover)] text-[var(--ink-mute)] transition-all duration-300 group-hover:bg-[var(--accent)] group-hover:text-white">
                <ArrowUpRight size={13} />
              </span>
            </span>
            <span className="text-[13.5px] font-medium leading-[1.55] tracking-tight text-[var(--ink-soft)] transition-colors group-hover:text-[var(--ink)]">
              {s.q}
            </span>
          </motion.button>
        ))}
      </div>

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 0.42, duration: 0.5 }}
        className="mt-9 flex flex-wrap items-center justify-center gap-x-5 gap-y-2 text-[11.5px] font-medium text-[var(--ink-faint)]"
      >
        <span className="flex items-center gap-1.5">
          <Cpu size={12.5} />
          {ready ? model || "本机模型" : "模型加载中"}
        </span>
        <span className="flex items-center gap-1.5">
          <HardDrive size={12.5} />
          全本地推理
        </span>
        <span className="flex items-center gap-1.5">
          <ShieldCheck size={12.5} />
          原文引用核验
        </span>
      </motion.div>
    </div>
  );
}
