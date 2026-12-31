"""多向量库路由注册表测试（使用临时注册表副本与临时目录，绝不修改真实 configs/vectorstores.json）。"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.retrieval import store_router

LEGACY = store_router.LEGACY_STORE_ID


class TestStoreRouterRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="store_router_test_")
        real_reg = store_router.REGISTRY_PATH
        with open(real_reg, encoding="utf-8") as fh:
            data = json.load(fh)
        # 测试副本里不放 v2-section 干扰，只保留 v1-legacy 基线
        data["default"] = LEGACY
        data["stores"] = {k: v for k, v in data["stores"].items() if k == LEGACY}
        self.reg_path = os.path.join(self.tmp, "vectorstores.json")
        with open(self.reg_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=2)

        self._p1 = mock.patch.object(store_router, "REGISTRY_PATH", self.reg_path)
        self._p2 = mock.patch.object(store_router, "_ACTIVE_OVERRIDE", None)
        self._p1.start()
        self._p2.start()
        self.addCleanup(self._p1.stop)
        self.addCleanup(self._p2.stop)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _make_fake_built_store(self, name: str) -> str:
        """在临时目录造一个满足 is_built 判据的假库目录（不启动真 Chroma）。"""
        pdir = os.path.join(self.tmp, name)
        os.makedirs(pdir, exist_ok=True)
        with open(os.path.join(pdir, "chroma.sqlite3"), "wb") as fh:
            fh.write(b"0" * 10000)
        with open(os.path.join(pdir, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump({"stats": {"manual_chunks": 5, "manual_figures": 2},
                       "source_root": f"vectorstores/{name}/extracted"}, fh)
        return pdir

    def test_v1_legacy_is_readonly_and_protected(self):
        spec = store_router.get_store_spec(LEGACY)
        self.assertTrue(spec.readonly)
        self.assertTrue(spec.is_built())
        with self.assertRaises(PermissionError):
            store_router.assert_writable_target(spec.persist_dir)
        with self.assertRaises(PermissionError):
            store_router.unregister_store(LEGACY)
        with self.assertRaises(PermissionError):
            store_router.register_store(LEGACY, os.path.join(self.tmp, "evil"))
        # 保护不被绕过：v1 的 persist_dir 仍指向原 vectorstore
        self.assertEqual(os.path.normcase(store_router.get_store_spec(LEGACY).persist_dir),
                         os.path.normcase(store_router.LEGACY_PERSIST_DIR))

    def test_register_arbitrary_multiple_stores_and_switch(self):
        """可注册第 3、第 4 个任意库并切换，不局限于两个库。"""
        for sid in ("v3-alpha", "v4-beta", "custom-05"):
            pdir = self._make_fake_built_store(sid)
            store_router.register_store(sid, pdir, label=f"测试库 {sid}")
            self.assertTrue(store_router.get_store_spec(sid).is_built())

        # 默认 source_root 自包含（persist_dir/extracted），不是 data/extracted
        sp = store_router.get_store_spec("v3-alpha")
        self.assertEqual(os.path.normcase(sp.source_root),
                         os.path.normcase(os.path.join(sp.persist_dir, "extracted")))

        # 更新时不传 label/source_root 不覆盖旧值（回归保护）
        store_router.register_store("v3-alpha", sp.persist_dir, chunk_max=360)
        sp2 = store_router.get_store_spec("v3-alpha")
        self.assertEqual(sp2.label, "测试库 v3-alpha")
        self.assertEqual(sp2.chunk_max, 360)
        self.assertEqual(os.path.normcase(sp2.source_root), os.path.normcase(sp.source_root))

        # 进程内切换不写 default；persist=True 写 default
        with mock.patch.object(store_router, "get_index", return_value=object()):
            store_router.switch_store("v4-beta", persist=False, warmup=True)
            self.assertEqual(store_router.resolve_active_store_id(), "v4-beta")
            self.assertEqual(store_router.load_registry()["default"], LEGACY)
            store_router.switch_store("custom-05", persist=True, warmup=True)
            self.assertEqual(store_router.load_registry()["default"], "custom-05")

    def test_unbuilt_store_cannot_be_default_or_active(self):
        pdir = os.path.join(self.tmp, "empty_store")
        os.makedirs(pdir, exist_ok=True)
        store_router.register_store("not-built", pdir)
        self.assertFalse(store_router.get_store_spec("not-built").is_built())
        with self.assertRaises(FileNotFoundError):
            store_router.set_default_store("not-built")

    def test_unregister_keeps_files_by_default_and_never_deletes_protected(self):
        pdir = self._make_fake_built_store("to-unreg")
        store_router.register_store("to-unreg", pdir, readonly=False)
        store_router.unregister_store("to-unreg", delete_files=False)
        self.assertNotIn("to-unreg", store_router.load_registry()["stores"])
        self.assertTrue(os.path.isdir(pdir), "默认注销绝不删磁盘文件")

        # readonly 库注销时即便指定 delete_files 也不删目录
        pdir2 = self._make_fake_built_store("readonly-unreg")
        store_router.register_store("readonly-unreg", pdir2, readonly=True)
        with self.assertRaises(PermissionError):
            store_router.unregister_store("readonly-unreg", delete_files=True)
        self.assertTrue(os.path.isdir(pdir2), "readonly 库拒绝删文件时目录必须保留")
        store_router.unregister_store("readonly-unreg", delete_files=False)
        self.assertTrue(os.path.isdir(pdir2), "readonly 库纯注销保留文件")

        # 受保护目录禁止 delete_files 递归删除
        p_ext = store_router.LEGACY_SOURCE_ROOT
        store_router.register_store("bad-target", p_ext)
        with self.assertRaises(PermissionError):
            store_router.unregister_store("bad-target", delete_files=True)
        self.assertTrue(os.path.isdir(p_ext))
        # 清理测试副本中的 bad-target（内存临时注册表，不落真实盘）
        reg = store_router.load_registry()
        reg["stores"].pop("bad-target", None)

    def test_out_path_isolated_for_non_legacy(self):
        other = "v9-other"
        p_legacy = store_router.out_path_for_store(os.path.join(ROOT, "docs", "e2e-result.json"), LEGACY)
        p_other = store_router.out_path_for_store(os.path.join(ROOT, "docs", "e2e-result.json"), other)
        self.assertTrue(p_legacy.endswith("e2e-result.json"))
        self.assertTrue(p_other.endswith(f"e2e-result.{other}.json"))

    def test_store_selection_variables_from_registry_and_env(self):
        """换库总开关：注册表顺序自动选第二库/OCR 参考库，环境变量可覆盖（测试不写死库名）。"""
        pa = self._make_fake_built_store("v-test-a")
        pb = self._make_fake_built_store("v-test-b")
        store_router.register_store("v-test-a", pa, label="A")
        store_router.register_store("v-test-b", pb, label="B")
        ext_a = os.path.join(pa, "extracted", "docA")
        os.makedirs(ext_a, exist_ok=True)
        with open(os.path.join(ext_a, "elements.jsonl"), "w", encoding="utf-8") as fh:
            fh.write('{"text":"x"}\n')

        with mock.patch.dict(os.environ, {}, clear=False):
            for k in (store_router.ENV_STORE_KEY, store_router.ENV_EVAL_STORE_KEY,
                      store_router.ENV_SECOND_STORE_KEY, store_router.ENV_OCR_REF_STORE_KEY):
                os.environ.pop(k, None)
            # 1) 运行时总开关 VECTOR_STORE 可切任意已注册库
            with mock.patch.dict(os.environ, {store_router.ENV_STORE_KEY: "v-test-b"}):
                self.assertEqual(store_router.resolve_active_store_id(), "v-test-b")
            # 2) 第二库默认自动取非 legacy 的已建库；环境变量优先
            self.assertEqual(store_router.resolve_secondary_store_id(LEGACY), "v-test-a")
            with mock.patch.dict(os.environ, {store_router.ENV_SECOND_STORE_KEY: "v-test-b"}):
                self.assertEqual(store_router.resolve_secondary_store_id(LEGACY), "v-test-b")
            # 3) 评测锚点源库默认 legacy，可由 RAG_EVAL_STORE 覆盖
            self.assertEqual(store_router.resolve_eval_store_id(), LEGACY)
            with mock.patch.dict(os.environ, {store_router.ENV_EVAL_STORE_KEY: "v-test-a"}):
                self.assertEqual(store_router.resolve_eval_store_id(), "v-test-a")
            # 4) OCR 参考库自动选含 elements.jsonl 的已建库；环境变量优先
            self.assertEqual(store_router.resolve_ocr_ref_store_id(), "v-test-a")
            with mock.patch.dict(os.environ, {store_router.ENV_OCR_REF_STORE_KEY: "v-test-b"}):
                self.assertEqual(store_router.resolve_ocr_ref_store_id(), "v-test-b")

    def test_pop_store_id_arg_preserves_positional_args(self):
        argv = ["run_benchmark.py", "mock", "5", "--store-id", "v3-alpha", "extra"]
        sid = store_router.pop_store_id_arg(argv)
        self.assertEqual(sid, "v3-alpha")
        self.assertEqual(argv, ["run_benchmark.py", "mock", "5", "extra"])


class TestGradioStoreSwitchCallback(unittest.TestCase):
    """防回归：store_router.switch_store 返回 status_payload() dict 时，Gradio 回调不得按 StoreSpec 属性访问。"""

    def test_on_store_change_handles_dict_return(self):
        from app.app import on_store_change
        fake_payload = {"active": "v9-test", "default": LEGACY, "items": []}
        fake_spec = store_router.StoreSpec(
            store_id="v9-test", label="测试库", persist_dir="x", source_root="y",
            strategy_desc="语义小节测试策略")
        fake_agent = mock.Mock()
        fake_agent.index.stats.return_value = {"manual_chunks": 123, "manual_figures": 45}
        with mock.patch.object(store_router, "switch_store", return_value=fake_payload) as m_sw, \
             mock.patch.object(store_router, "get_store_spec", return_value=fake_spec), \
             mock.patch("app.app.get_agent", return_value=fake_agent):
            msg = on_store_change("v9-test")
        m_sw.assert_called_once_with("v9-test", persist=False, warmup=True)
        self.assertIn("当前向量库", msg)
        self.assertNotIn("切换失败", msg)
        self.assertIn("v9-test", msg)
        self.assertIn("123 片段 / 45 插图", msg)

    def test_on_store_change_failure_message(self):
        from app.app import on_store_change
        with mock.patch.object(store_router, "switch_store", side_effect=KeyError("未注册")):
            msg = on_store_change("missing")
        self.assertIn("向量库切换失败", msg)


if __name__ == "__main__":
    unittest.main()
