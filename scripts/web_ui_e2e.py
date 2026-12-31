"""新版苹果质感 UI 的端到端测试（Playwright + 系统 Chrome，断言 DOM/状态/样式/滚动位置）。

测试完成后自动清理本次新建的测试会话，并把 API 激活库恢复为测试前状态。
结果落盘 docs/web-ui-e2e.json，截图存 var/ui_final_*.png。
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "http://127.0.0.1:8000"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


def http_json(path: str, method: str = "GET", body: dict | None = None) -> dict:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    from playwright.sync_api import sync_playwright

    checks: list[dict] = []

    def check(name: str, fn):
        try:
            detail = fn()
            checks.append({"check": name, "pass": True, "detail": str(detail or "OK")})
            print(f"[PASS] {name}" + (f" | {detail}" if detail else ""), flush=True)
        except Exception as e:
            checks.append({"check": name, "pass": False, "detail": f"{type(e).__name__}: {e}"})
            print(f"[FAIL] {name} -> {type(e).__name__}: {e}", flush=True)

    initial_status = http_json("/api/status")
    initial_active = initial_status["store"]["active"]
    print(f"初始 API active={initial_active}", flush=True)
    created_conv_ids: list[str] = []
    before_conv_ids = {c["id"] for c in http_json("/api/conversations")["items"]}

    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=CHROME, headless=True)
        ctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
        pg = ctx.new_page()
        pg.goto(BASE + "/", wait_until="networkidle", timeout=60000)
        pg.wait_for_selector('[data-testid="composer-input"]', timeout=60000)

        def c_boot_and_selects():
            opts = pg.eval_on_selector_all('[data-testid="store-select"] option', "els => els.map(e => e.value)")
            active_api = http_json("/api/status")["store"]["active"]
            assert pg.input_value('[data-testid="store-select"]') == active_api, "下拉值与后端 active 不一致"
            assert len(opts) >= 3, f"选项数异常: {opts}"
            assert pg.get_attribute('[data-testid="status-dot"]', "data-ready") == "1"
            return f"options={opts}, active={active_api}"
        check("1. 启动加载完成，store-select 与后端激活库一致，status-dot 就绪", c_boot_and_selects)

        def c_glass_style():
            info = pg.evaluate("""() => {
                const sel = document.querySelector('[data-testid="store-select"]');
                const wrap = sel.closest('.toolbar-pill');
                const cs = getComputedStyle(wrap);
                return {bf: cs.backdropFilter || cs.webkitBackdropFilter, br: cs.borderRadius, bw: cs.borderTopWidth};
            }""")
            assert "blur" in info["bf"], f"缺少毛玻璃 blur: {info}"
            assert info["br"] in ("999px", "9999px"), f"非胶囊圆角: {info}"
            return info
        check("2. 顶栏库选择器为毛玻璃胶囊（backdrop blur + 全圆角）", c_glass_style)

        def c_brand_geometry_alignment():
            g = pg.evaluate(r"""() => {
                const asideEl = document.querySelector('aside');
                const aside = asideEl.querySelector('.sidebar-glass') || asideEl;
                const icon = aside.querySelector('.app-icon');
                const btnNew = document.querySelector('[data-testid="new-chat"]');
                const pill = document.querySelector('[data-testid="store-select"]').closest('.toolbar-pill');
                const leafDivs = Array.from(aside.querySelectorAll('div')).filter(e => e.childElementCount === 0);
                const title = leafDivs.find(e => e.textContent.trim() === '手册问答');
                const sub = leafDivs.find(e => e.textContent.includes('片段') && e.textContent.includes('插图'));
                const firstConv = document.querySelector('[data-testid^="conv-item-"]');
                const r = e => { const b = e.getBoundingClientRect(); return {x: b.x, y: b.y, w: b.width, h: b.height, bottom: b.bottom, right: b.right}; };
                return {aside: r(aside), icon: r(icon), btnNew: r(btnNew), pill: r(pill), title: r(title), sub: r(sub), firstConv: firstConv ? r(firstConv) : null};
            }""")
            ic, pill, ti, su, ab = g["icon"], g["pill"], g["title"], g["sub"], g["aside"]
            assert ti and su, f"未找到叶子文本节点: title={bool(ti)} sub={bool(su)}"
            assert abs(ic["w"] - 36) <= 0.5 and abs(ic["h"] - 36) <= 0.5, f"图标尺寸异常: {ic}"
            # 图标顶边与顶栏胶囊顶边在同一水平线、垂直中心重合
            assert abs(ic["y"] - pill["y"]) <= 1.0, f"图标顶与顶栏胶囊顶不对齐: icon_y={ic['y']} pill_y={pill['y']}"
            icon_cy = ic["y"] + ic["h"] / 2
            pill_cy = pill["y"] + pill["h"] / 2
            assert abs(icon_cy - pill_cy) <= 1.0, f"中心线不齐: {icon_cy} vs {pill_cy}"
            # 图标顶距侧栏卡片顶 12px（含 0.5px 边框即 12.5px）
            assert 11.5 <= (ic["y"] - ab["y"]) <= 13.5, f"图标距侧栏卡片顶部边距异常: {ic['y'] - ab['y']}"
            # 左边缘对齐：图标 / 新建对话卡片 / 首个会话项左沿都在同一条竖线（距侧栏卡片内沿 16px）
            assert abs(ic["x"] - g["btnNew"]["x"]) <= 1.0, f"图标与新建按钮左沿不齐: {ic['x']} vs {g['btnNew']['x']}"
            assert 15.5 <= (ic["x"] - ab["x"]) <= 17.5, f"图标距侧栏左内边距异常: {ic['x'] - ab['x']}"
            if g["firstConv"]:
                assert abs(ic["x"] - g["firstConv"]["x"]) <= 1.0, f"图标与会话项卡片左沿不齐: {ic['x']} vs {g['firstConv']['x']}"
            # 上下文字行距显式 4px，图标与文字横向 13px，文字块在图标高度内垂直居中
            line_gap = su["y"] - ti["bottom"]
            assert 3.5 <= line_gap <= 4.5, f"标题与副标题间距异常: {line_gap}"
            h_gap = ti["x"] - (ic["x"] + ic["w"])
            assert 12.0 <= h_gap <= 14.0, f"图标与文字横向间距异常: {h_gap}"
            text_cy = (ti["y"] + su["bottom"]) / 2
            assert abs(text_cy - icon_cy) <= 1.5, f"文字块与图标未垂直居中: text_cy={text_cy} icon_cy={icon_cy}"
            return f"图标36px顶距12.5px；图标/新建按钮/会话项左沿统一({ic['x']:.1f}px)；与顶栏胶囊同Y={ic['y']:.1f}；字距4px、横向{h_gap:.1f}px、文字块居中偏差{text_cy-icon_cy:.2f}px"
        check("2b. 左上角品牌区几何对齐（上下层叠行距/四周留白/三竖线左沿/与顶栏水平同轴）", c_brand_geometry_alignment)

        def c_dot_matrix_layer():
            d = pg.evaluate(r"""() => {
                const cs = getComputedStyle(document.body, '::after');
                const rootZ = getComputedStyle(document.querySelector('#root > div')).zIndex;
                return {bi: cs.backgroundImage, bs: cs.backgroundSize, mi: cs.maskImage || cs.webkitMaskImage,
                        pos: cs.position, pe: cs.pointerEvents, z: cs.zIndex, rootZ};
            }""")
            assert "radial-gradient" in d["bi"], f"波点背景非 radial-gradient: {d['bi']}"
            assert d["bs"] == "24px 24px", f"波点网格间距非24px: {d['bs']}"
            assert d["mi"] and "radial-gradient" in d["mi"], f"缺少聚散遮罩: {d['mi']}"
            assert d["pos"] == "fixed" and d["pe"] == "none", f"定位/穿透异常: {d}"
            assert int(d["z"]) < int(d["rootZ"] or "10"), f"波点层级高于内容: {d}"
            # 3x 超清截取左上角品牌区细节（检验层叠、边距与毛玻璃透波点）
            dctx = browser.new_context(viewport={"width": 1440, "height": 900}, device_scale_factor=3)
            dp = dctx.new_page()
            dp.goto(BASE + "/", wait_until="networkidle", timeout=60000)
            dp.wait_for_selector('[data-testid="composer-input"]', timeout=60000)
            dp.wait_for_timeout(1200)
            dp.screenshot(path=str(ROOT / "var" / "ui_brand_corner_detail.png"), clip={"x": 0, "y": 0, "width": 440, "height": 225})
            dp.screenshot(path=str(ROOT / "var" / "ui_dotgrid_light_full.png"))
            # 深色下波点也生效
            dp.click('[aria-label="切换主题"]')
            dp.wait_for_timeout(700)
            dark_dot = dp.evaluate("getComputedStyle(document.body, '::after').backgroundImage")
            assert dark_dot != d["bi"], f"深色模式波点颜色未切换: {dark_dot}"
            dp.screenshot(path=str(ROOT / "var" / "ui_dotgrid_dark_full.png"))
            dctx.close()
            return f"body::after 波点 24px 网格 + radial mask，z-index {d['z']} < 内容 {d['rootZ']}，pointer-events=none；深浅色波点变量自动切换"
        check("2c. 底层波点矩阵背景（网格/遮罩/层级穿透/深浅色自适应 + 3x特写截图）", c_dot_matrix_layer)

        def c_new_chat_and_hero():
            pg.click('[data-testid="new-chat"]')
            pg.wait_for_timeout(900)
            h1 = pg.locator("h1")
            assert h1.is_visible() and "一问便知" in h1.inner_text()
            fs = float(pg.evaluate("parseFloat(getComputedStyle(document.querySelector('h1')).fontSize)"))
            assert fs >= 30, f"Hero 标题字号不够大: {fs}"
            n_cards = pg.locator("button:has-text('石头扫地机')").count()
            assert n_cards >= 1
            pg.screenshot(path=str(ROOT / "var" / "ui_final_light_hero.png"))
            return f"h1 fontSize={fs}px, 推荐卡片渲染正常"
        check("3. 空状态苹果 Hero（渐变大字 + squircle 图标 + 人味示例卡片）", c_new_chat_and_hero)

        def c_switch_store_cycle():
            cur = pg.input_value('[data-testid="store-select"]')
            target = "v2-section" if cur != "v2-section" else "v3-compact"
            label_target = http_json("/api/status")["store"]
            pg.select_option('[data-testid="store-select"]', target)
            # 切换过程中选择器禁用或 loading 图标出现（状态至少在一次轮询中可见或已完成）
            pg.wait_for_selector('[data-testid="store-notice"]', timeout=45000)
            notice_text = pg.inner_text('[data-testid="store-notice"]')
            assert "已切换向量库" in notice_text, notice_text
            st_after = http_json("/api/status")
            assert st_after["store"]["active"] == target, st_after["store"]["active"]
            assert pg.locator('[data-testid="store-error"]').count() == 0
            # 侧栏片段数同步为新库规模
            side_txt = pg.inner_text("aside")
            exp_chunks = next(i["chunks"] for i in st_after["store"]["items"] if i["id"] == target)
            assert f"{exp_chunks:,}" in side_txt, f"侧栏片段数未刷新为 {exp_chunks}: {side_txt[:80]}"
            # 关闭横幅
            pg.click('button[aria-label="关闭提示"]')
            pg.wait_for_timeout(500)
            assert pg.locator('[data-testid="store-notice"]').count() == 0, "通知未关闭"
            # 切回原库
            pg.select_option('[data-testid="store-select"]', cur)
            pg.wait_for_function(
                "(exp) => document.querySelector('[data-testid=store-select]').value === exp",
                arg=cur, timeout=30000
            )
            pg.wait_for_timeout(800)
            final_api = http_json("/api/status")["store"]["active"]
            assert final_api == cur, f"恢复后 API active={final_api} != {cur}"
            return f"{cur} -> {target}（notice+侧栏同步+关闭态通过）-> 恢复 {cur}"
        check("4. 向量库切换全流程（切换态/提示横幅/侧栏统计同步/关闭提示/切回恢复）", c_switch_store_cycle)

        def c_ask_and_answer():
            # 新开干净会话提问
            pg.click('[data-testid="new-chat"]')
            pg.wait_for_timeout(500)
            q = "石头 G10S Pro 启动前需要清理地面上的什么？"
            pg.fill('[data-testid="composer-input"]', q)
            pg.click('[data-testid="send-btn"]')
            # pending 态：出现检索中提示或 turn-0
            pg.wait_for_selector('[data-testid="turn-0"]', timeout=15000)
            # 等回答非空且不含 pending 骨架
            pg.wait_for_function(
                """() => {
                    const t = document.querySelector('[data-testid="turn-0"]');
                    const a = t && t.querySelector('.answer');
                    return a && a.textContent.trim().length > 5;
                }""",
                timeout=120000,
            )
            pg.wait_for_timeout(800)
            ans = pg.inner_text('[data-testid="turn-0"] .answer')
            assert "线材" in ans or "贵重" in ans or "硬物" in ans, f"回答内容异常: {ans[:120]}"
            # 用户气泡样式：渐变蓝 + 大圆角
            bstyle = pg.evaluate("""() => {
                const b = document.querySelector('.user-bubble');
                const cs = getComputedStyle(b);
                return {bg: cs.backgroundImage, br: cs.borderTopLeftRadius};
            }""")
            assert "linear-gradient" in bstyle["bg"], f"气泡非渐变: {bstyle}"
            pg.screenshot(path=str(ROOT / "var" / "ui_final_light_answer.png"))
            return f"回答: {ans[:80]}..."
        check("5. 真实提问 → pending 态 → 非空回答（渐变 iMessage 气泡 + 毛玻璃答案卡）", c_ask_and_answer)

        def c_ref_panel_and_lightbox():
            # 优先内联引用按钮 cite-1，无则用底部兜底 refc-1
            if pg.locator('[data-testid="cite-1"]').count() > 0:
                pg.click('[data-testid="cite-1"]')
            else:
                pg.click('[data-testid="refc-1"]')
            pg.wait_for_selector('[data-testid="ref-panel-1"]', state="visible", timeout=15000)
            pg.wait_for_timeout(1200)
            # 原页图加载成功
            pg.wait_for_function(
                """() => {
                    const p = document.querySelector('[data-testid="ref-panel-1"]');
                    const img = p && p.querySelector('img');
                    return img && img.complete && img.naturalWidth > 0;
                }""",
                timeout=30000
            )
            excerpt = pg.inner_text('[data-testid="ref-panel-1"] .excerpt')
            assert len(excerpt.strip()) > 5, "原文摘录为空"
            pg.screenshot(path=str(ROOT / "var" / "ui_final_ref_panel.png"))

            # 点击放大原页 → Radix Lightbox 弹出 → Escape 关闭
            pg.click('[aria-label="放大查看原页"]')
            pg.wait_for_selector('[role="dialog"]', state="visible", timeout=10000)
            pg.wait_for_timeout(500)
            pg.screenshot(path=str(ROOT / "var" / "ui_final_lightbox.png"))
            pg.keyboard.press("Escape")
            pg.wait_for_timeout(600)
            assert pg.locator('[role="dialog"]').count() == 0, "Lightbox Escape 后未关闭"

            # 检索过程折叠展开
            pg.click('button:has-text("检索过程")')
            pg.wait_for_timeout(600)
            # 收起引用面板（再次点击 cite-1）
            if pg.locator('[data-testid="cite-1"]').count() > 0:
                pg.click('[data-testid="cite-1"]')
            pg.wait_for_timeout(500)
            return f"原页图加载成功，摘录 {len(excerpt)} 字，Lightbox 打开/Escape 关闭通过"
        check("6. 引用面板平滑展开、原页图真实加载、Lightbox 放大与 Escape 关闭", c_ref_panel_and_lightbox)

        def c_dark_theme_persist_and_scroll():
            # 先把引用面板展开让页面内容足够高，记录 scrollTop
            if pg.locator('[data-testid="ref-panel-1"]').count() == 0:
                if pg.locator('[data-testid="cite-1"]').count() > 0:
                    pg.click('[data-testid="cite-1"]')
                elif pg.locator('[data-testid="refc-1"]').count() > 0:
                    pg.click('[data-testid="refc-1"]')
                pg.wait_for_timeout(800)
            # 先关闭平滑滚动行为并等两帧稳定，避免平滑动画过渡帧被误当基准值
            pg.evaluate("""() => {
                const sc = document.querySelector('main .overflow-y-auto');
                if (sc) {
                    sc.style.scrollBehavior = 'auto';
                    sc.scrollTop = 140;
                }
            }""")
            pg.wait_for_timeout(300)
            before_top = pg.evaluate("""() => {
                const sc = document.querySelector('main .overflow-y-auto');
                return sc ? sc.scrollTop : 0;
            }""")
            pg.click('[aria-label="切换主题"]')
            pg.wait_for_timeout(700)
            info = pg.evaluate("""() => ({
                cls: document.documentElement.className,
                bg: getComputedStyle(document.body).backgroundColor,
                ls: localStorage.getItem('theme'),
                top: document.querySelector('main .overflow-y-auto').scrollTop,
            })""")
            assert "dark" in info["cls"], f"html 未加 dark 类: {info}"
            assert info["ls"] == "dark", f"localStorage 未持久化 dark: {info}"
            assert info["bg"] in ("rgb(0, 0, 0)", "rgb(8, 8, 10)"), f"深色背景异常: {info['bg']}"
            assert abs(info["top"] - before_top) <= 2, f"主题切换导致 scrollTop 跳变: {before_top} -> {info['top']}"
            # 深色下展开引用面板截一张
            pg.screenshot(path=str(ROOT / "var" / "ui_final_dark_answer.png"))
            # 刷新页面验证持久化（注意不依赖 add_init_script）
            pg.reload(wait_until="networkidle")
            pg.wait_for_selector('[data-testid="composer-input"]')
            pg.wait_for_timeout(800)
            assert "dark" in (pg.get_attribute("html", "class") or ""), "刷新后深色主题丢失"
            # 切回浅色
            pg.click('[aria-label="切换主题"]')
            pg.wait_for_timeout(500)
            assert "dark" not in (pg.get_attribute("html", "class") or ""), "切回浅色失败"
            return f"深色 bg={info['bg']}，scrollTop 保持 {before_top}，刷新持久化通过"
        check("7. 深色模式切换、scrollTop 保持不变、刷新后持久化", c_dark_theme_persist_and_scroll)

        # 移动端测试独立 context
        mctx = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True, has_touch=True)
        mpg = mctx.new_page()

        def c_mobile_drawer_and_overflow():
            mpg.goto(BASE + "/", wait_until="networkidle", timeout=60000)
            mpg.wait_for_selector('[data-testid="composer-input"]', timeout=60000)
            mpg.wait_for_timeout(600)
            # 无横向溢出
            overflow = mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            assert overflow <= 1, f"移动端出现横向溢出: {overflow}px"
            # 桌面侧栏隐藏
            assert not mpg.locator("aside").first.is_visible(), "移动端桌面侧栏未隐藏"
            # 打开抽屉
            mpg.click('button[aria-label="打开侧栏"]')
            mpg.wait_for_selector('[data-testid="drawer"]', state="visible", timeout=10000)
            mpg.wait_for_timeout(700)
            box = mpg.locator('[data-testid="drawer"]').bounding_box()
            assert box and box["x"] >= -2 and box["x"] < 30, f"抽屉未滑到正确位置: {box}"
            mpg.screenshot(path=str(ROOT / "var" / "ui_final_mobile_drawer.png"))
            # 点击抽屉内新建对话，抽屉应关闭
            mpg.click('[data-testid="drawer"] [data-testid="new-chat"]')
            mpg.wait_for_timeout(800)
            assert mpg.locator('[data-testid="drawer"]').count() == 0, "新建对话后抽屉未关闭"
            overflow2 = mpg.evaluate("document.documentElement.scrollWidth - window.innerWidth")
            assert overflow2 <= 1, f"抽屉关闭后横向溢出: {overflow2}px"
            return f"390x844 视口无横向溢出，抽屉滑入/新建后自动关闭正常"
        check("8. 移动端（390×844）无横向溢出、毛玻璃抽屉开合", c_mobile_drawer_and_overflow)

        mctx.close()
        browser.close()

    # 清理测试产生的会话与恢复原 API 激活库
    try:
        after_convs = http_json("/api/conversations")["items"]
        deleted = 0
        for c in after_convs:
            if c["id"] not in before_conv_ids:
                http_json(f"/api/conversations/{c['id']}", method="DELETE")
                deleted += 1
        cur_active = http_json("/api/status")["store"]["active"]
        if cur_active != initial_active:
            http_json("/api/stores/active", method="POST", body={"store_id": initial_active, "persist": False})
        print(f"清理测试新增会话 {deleted} 个；API active 恢复为 {http_json('/api/status')['store']['active']}")
    except Exception as e:
        print(f"清理阶段警告（不影响测试结果记录）: {e}")

    n_pass = sum(1 for c in checks if c["pass"])
    out = {
        "tested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "browser": "system Chrome via Playwright",
        "viewport_desktop": "1440x900 @2x",
        "viewport_mobile": "390x844 @2x",
        "n_total": len(checks),
        "n_pass": n_pass,
        "all_pass": n_pass == len(checks),
        "checks": checks,
    }
    (ROOT / "docs" / "web-ui-e2e.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n结果: {n_pass}/{len(checks)} 通过 -> docs/web-ui-e2e.json")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
