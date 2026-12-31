"""前端交互冒烟测试（Playwright + 系统 Chrome，不下载 Chromium）。

断言的是「交互与状态」，不是像素：截图只留档看版式。
覆盖：空态 → 提问 → 引用展开 → 原页加载 → 追问接续 → 深色 → 移动端抽屉。
"""
from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import sync_playwright, expect

BASE = os.environ.get("WEB_BASE", "http://127.0.0.1:8000")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "web", "test-output")
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

results: list[tuple[bool, str]] = []


def check(cond: bool, msg: str) -> None:
    results.append((bool(cond), msg))
    print(("  PASS  " if cond else "  FAIL  ") + msg, flush=True)


def main() -> int:
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME, headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        ctx = browser.new_context(viewport={"width": 1440, "height": 900},
                                  locale="zh-CN", device_scale_factor=2)
        page = ctx.new_page()
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        page.goto(BASE, wait_until="networkidle", timeout=180_000)
        page.wait_for_selector('[data-testid="composer-input"]', timeout=180_000)
        check(page.locator('[data-testid="status-dot"]').get_attribute("data-ready") == "1",
              "状态点显示已就绪")

        # 空态：先新建会话，避免被上次的历史会话顶掉
        page.locator('[data-testid="new-chat"]').first.click()
        page.wait_for_timeout(600)
        check(page.get_by_text("想查哪一项操作？").count() >= 1, "新建会话后显示空态标题")
        page.screenshot(path=os.path.join(OUT, "01-empty-light.png"))

        # 提问
        inp = page.locator('[data-testid="composer-input"]')
        inp.fill("石头 G10S Pro 启动前需要清理地面上的什么？")
        check(page.locator('[data-testid="send-btn"]').is_enabled(), "有输入时发送按钮可用")
        inp.press("Enter")

        page.wait_for_selector('[data-testid="turn-0"]', timeout=30_000)
        check(page.get_by_text("正在检索手册并核对原文").count() >= 1
              or page.locator('[data-testid="turn-0"] .answer').count() >= 1,
              "提问后出现等待态或答案")

        page.wait_for_selector('[data-testid="turn-0"] .answer', timeout=180_000)
        answer = page.locator('[data-testid="turn-0"] .answer').inner_text().strip()
        check(len(answer) > 4, f"回答非空（{len(answer)} 字）")

        # 引用：内联编号或尾部「依据」条，二者必有其一
        inline = page.locator('[data-testid="turn-0"] .cite').count()
        chips = page.locator('[data-testid="turn-0"] [data-testid^="refc-"]').count()
        check(inline + chips >= 1, f"引用控件存在（内联 {inline} / 尾部 {chips}）")

        target = (page.locator('[data-testid="turn-0"] .cite').first
                  if inline else page.locator('[data-testid="turn-0"] [data-testid^="refc-"]').first)
        target.click()
        page.wait_for_selector('[data-testid="turn-0"] [data-testid^="ref-panel-"]', timeout=15_000)
        panel = page.locator('[data-testid="turn-0"] [data-testid^="ref-panel-"]').first
        check(panel.is_visible(), "点击引用展开原文面板")

        img = panel.locator("img").first
        img.wait_for(state="visible", timeout=30_000)
        page.wait_for_function(
            "() => { const i=document.querySelector('[data-testid=turn-0] [data-testid^=ref-panel-] img');"
            " return !!i && i.complete && i.naturalWidth > 200; }", timeout=30_000)
        src = img.get_attribute("src") or ""
        check("/api/page/" in src, f"原页图来自 /api/page/（{src.split('/api/')[-1]}）")
        check(panel.get_by_text("PDF 第").count() >= 1, "面板显示 PDF 页码")
        page.screenshot(path=os.path.join(OUT, "02-answer-with-refs.png"))

        # 追问：证明同一会话历史被带进下一轮
        inp.fill("这个滤网多久清洗一次？")
        inp.press("Enter")
        page.wait_for_selector('[data-testid="turn-1"] .answer', timeout=180_000)
        second = page.locator('[data-testid="turn-1"] .answer').inner_text().strip()
        check(len(second) > 4, f"追问能继续作答（{len(second)} 字）")
        page.screenshot(path=os.path.join(OUT, "03-followup.png"))

        # 深色
        page.get_by_label("切换主题").click()
        page.wait_for_timeout(600)
        check(page.evaluate("document.documentElement.classList.contains('dark')"),
              "深色模式生效")
        page.screenshot(path=os.path.join(OUT, "04-dark.png"))

        # 移动端：侧栏收起、抽屉可开
        mobile = browser.new_context(viewport={"width": 390, "height": 844},
                                     locale="zh-CN", device_scale_factor=2)
        mp = mobile.new_page()
        mp.on("pageerror", lambda e: errors.append("mobile:" + str(e)))
        mp.goto(BASE, wait_until="networkidle", timeout=180_000)
        mp.wait_for_selector('[data-testid="composer-input"]', timeout=60_000)
        check(not mp.get_by_text("最近会话").is_visible(), "移动端侧栏默认收起")
        mp.get_by_label("打开侧栏").click()
        mp.wait_for_timeout(500)
        check(mp.locator('[data-testid="drawer"]').is_visible(), "移动端点开抽屉显示会话列表")
        mp.screenshot(path=os.path.join(OUT, "05-mobile-drawer.png"))

        check(len(errors) == 0, f"页面无 JS 异常（{errors[:2]}）")
        browser.close()

    failed = [m for ok, m in results if not ok and m]
    print("\n结果：%d 通过 / %d 失败" % (len(results) - len(failed), len(failed)), flush=True)
    print("截图目录：" + OUT, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
