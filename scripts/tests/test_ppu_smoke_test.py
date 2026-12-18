#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ppu_smoke_test.py 的本地无卡单元测试（含脱敏断言）。"""

import os
import sys
import types
import unittest

SCRIPT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ppu_smoke_test import CaseResult, build_crcr_reports, detect_accelerator_backend


class PpuSmokeTestUnit(unittest.TestCase):
    def test_detect_accelerator_backend_does_not_query_device_name(self):
        def forbidden_name(_idx):
            raise AssertionError("Should not query hardware device name")

        fake_cuda = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 1,
                get_device_name=forbidden_name,
            ),
        )
        self.assertEqual(detect_accelerator_backend(fake_cuda), ("cuda", 1))

        fake_cpu = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        self.assertEqual(detect_accelerator_backend(fake_cpu), ("cpu", 0))

    def test_build_crcr_reports_contains_only_sanitized_counts(self):
        cases = [
            CaseResult(
                name="test_accelerator_available",
                classname="AcceleratorSmokeSuite",
                status="passed",
                duration=0.05,
            ),
            CaseResult(
                name="test_matmul_fp32_and_low_precision",
                classname="AcceleratorSmokeSuite",
                status="failed",
                duration=1.25,
                message="AssertionError: diff too large",
                stacktrace="Traceback...",
            ),
        ]
        summary, failed = build_crcr_reports(cases)
        # 严格校验只包含标准计数字段，不泄漏设备型号/版本等内部信息
        self.assertEqual(set(summary.keys()), {"passed", "failed", "skipped", "total"})
        self.assertEqual(summary, {"passed": 1, "failed": 1, "skipped": 0, "total": 2})
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["name"], "test_matmul_fp32_and_low_precision")
        self.assertEqual(failed[0]["classname"], "AcceleratorSmokeSuite")


if __name__ == "__main__":
    unittest.main()
