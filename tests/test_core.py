# -*- coding: utf-8 -*-
"""rs_core 离线单元测试（不联网、不需要 Streamlit/API Key）。

运行:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image

from rs_core import (
    compute_change_metrics,
    extract_json,
    format_rag_block,
    run_with_tools,
    search_knowledge,
    verify_change,
    verify_single,
)


class TestChangeMetrics(unittest.TestCase):
    def test_full_change(self):
        a = Image.new("RGB", (32, 32), (20, 20, 20))
        b = Image.new("RGB", (32, 32), (200, 200, 200))
        m = compute_change_metrics(a, b)
        self.assertEqual(m["changed_pixel_ratio"], 100.0)
        self.assertAlmostEqual(m["brightness_delta"], 180.0, delta=0.5)
        self.assertAlmostEqual(m["mean_abs_diff"], 180.0, delta=0.5)

    def test_identical(self):
        a = Image.new("RGB", (32, 32), (100, 100, 100))
        m = compute_change_metrics(a, a)
        self.assertEqual(m["changed_pixel_ratio"], 0.0)
        self.assertEqual(m["brightness_delta"], 0.0)

    def test_size_mismatch_resized(self):
        a = Image.new("RGB", (32, 32), (10, 10, 10))
        b = Image.new("RGB", (64, 48), (10, 10, 10))
        self.assertEqual(compute_change_metrics(a, b)["changed_pixel_ratio"], 0.0)


class TestRAG(unittest.TestCase):
    def test_hit_beijing_phenology(self):
        hits = search_knowledge("北京 10月 物候 玉米")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], "K1")
        self.assertIn("source", hits[0])

    def test_hit_shenzhen(self):
        hits = search_knowledge("深圳 城市扩张 建筑 变化检测")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["id"], "K11")

    def test_no_hit(self):
        self.assertEqual(search_knowledge("zzzzzz"), [])

    def test_format_block(self):
        block = format_rag_block(search_knowledge("北京 10月 物候 玉米"))
        self.assertIn("[K1]", block)
        self.assertIn("来源", block)
        self.assertEqual(format_rag_block([]), "（无匹配知识）")


class TestJson(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_code_fence(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})

    def test_noisy(self):
        self.assertEqual(
            extract_json('模型分析如下：\n{"a": 1}\n以上。'), {"a": 1}
        )

    def test_invalid(self):
        self.assertIsNone(extract_json("没有 JSON"))
        self.assertIsNone(extract_json(""))


class TestToolLoop(unittest.TestCase):
    def test_tool_then_final(self):
        replies = [
            '{"tool":"estimate_area","args":{"ratio":50}}',
            "最终结果：变化占比约 50%。",
        ]
        calls = []

        def fake_call(image_bytes, prompt):
            calls.append(prompt)
            return replies[len(calls) - 1], None

        state = {"tile_a": Image.new("RGB", (100, 100)), "tile_b": None}
        res, trace, err = run_with_tools(b"", "测试", state, fake_call)
        self.assertIsNone(err)
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["tool"], "estimate_area")
        self.assertEqual(trace[0]["result"]["changed_pixels"], 5000.0)
        self.assertIn("最终结果", res)
        self.assertIn("[工具返回 estimate_area]", calls[-1])

    def test_unknown_tool_retries(self):
        replies = [
            '{"tool":"not_exist","args":{}}',
            "最终结果。",
        ]
        calls = []

        def fake_call(image_bytes, prompt):
            calls.append(prompt)
            return replies[len(calls) - 1], None

        state = {"tile_a": Image.new("RGB", (64, 64)), "tile_b": None}
        res, trace, err = run_with_tools(b"", "测试", state, fake_call, max_steps=2)
        self.assertIsNone(err)
        self.assertEqual(trace, [])
        self.assertIn("不存在的工具", calls[-1])

    def test_error_propagates(self):
        res, trace, err = run_with_tools(
            b"", "p", {"tile_a": Image.new("RGB", (8, 8))},
            lambda b, p: (None, "超时"),
        )
        self.assertIsNone(res)
        self.assertEqual(trace, [])
        self.assertEqual(err, "超时")

    def test_change_metrics_tool(self):
        calls = []

        def fake_call(image_bytes, prompt):
            calls.append(prompt)
            if len(calls) == 1:
                return '{"tool":"change_metrics","args":{}}', None
            return "最终结论：水体面积减少。", None

        a = Image.new("RGB", (32, 32), (20, 20, 20))
        b = Image.new("RGB", (32, 32), (200, 200, 200))
        state = {"tile_a": a, "tile_b": b}
        res, trace, err = run_with_tools(b"", "测试", state, fake_call)
        self.assertIsNone(err)
        self.assertEqual(trace[0]["tool"], "change_metrics")
        self.assertEqual(trace[0]["result"]["changed_pixel_ratio"], 100.0)
        self.assertIn("水体面积减少", res)


class TestVerify(unittest.TestCase):
    def test_single_missing(self):
        issues = verify_single("只有一句话")
        self.assertEqual(len(issues), 3)

    def test_single_ok(self):
        text = "【主要地物】建筑\n【空间分布】东侧\n【时空推断】稳定"
        self.assertEqual(verify_single(text), [])

    def test_change_contradiction(self):
        text = (
            "【定量估算】约 40%\n【水体变化】无明显变化\n"
            "【植被/农田变化】无明显变化\n【建筑/人造地物】无明显变化\n"
            "【综合结论】无明显变化"
        )
        issues = verify_change(text, {"changed_pixel_ratio": 40.0})
        self.assertTrue(any("变化像素占比" in x for x in issues))

    def test_change_consistent(self):
        text = (
            "【定量估算】约 40%\n【水体变化】水体缩减\n"
            "【植被/农田变化】无明显变化\n【建筑/人造地物】新增建筑\n"
            "【综合结论】城市扩张"
        )
        self.assertEqual(verify_change(text, {"changed_pixel_ratio": 40.0}), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
