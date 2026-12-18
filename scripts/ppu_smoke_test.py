#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PyTorch 加速设备冒烟测试套件，产出符合 PyTorch CRCR (RFC-0054) 的精简 JSON 报告。

脱敏约定：
- 不调用任何 SMI/硬件查询命令；
- 不打印也不向 JSON/日志输出设备型号、显存容量、驱动版本、主机名、容器路径或内部 PyTorch 构建版本号；
- 仅验证加速设备可用性及基础张量/矩阵乘/自动求导正确性，并输出标准 passed/failed/skipped/total 计数。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass
class CaseResult:
    name: str
    classname: str
    status: str  # "passed" | "failed" | "skipped"
    duration: float
    message: str = ""
    stacktrace: str = ""


def detect_accelerator_backend(torch_module) -> tuple[str, int]:
    """探测 PyTorch 可用的加速后端类型与设备数量（不读取也不暴露任何设备型号名称）。

    返回 (device_type, device_count)。
    """
    for backend_name in ("ppu", "cuda", "xpu"):
        backend = getattr(torch_module, backend_name, None)
        if backend is not None and callable(getattr(backend, "is_available", None)):
            if backend.is_available():
                count = int(backend.device_count()) if callable(getattr(backend, "device_count", None)) else 1
                return backend_name, count
    return "cpu", 0


def _sync_device(torch_module, device_type: str) -> None:
    backend = getattr(torch_module, device_type, None)
    if backend is not None and callable(getattr(backend, "synchronize", None)):
        backend.synchronize()


def _run_case(name: str, fn: Callable[[], None], classname: str = "AcceleratorSmokeSuite") -> CaseResult:
    start = time.perf_counter()
    try:
        fn()
        duration = round(time.perf_counter() - start, 4)
        print(f"[PASS] {classname}.{name} ({duration:.3f}s)")
        return CaseResult(name=name, classname=classname, status="passed", duration=duration)
    except Exception as exc:
        duration = round(time.perf_counter() - start, 4)
        tb = traceback.format_exc()
        msg = f"{type(exc).__name__}: {exc}"
        print(f"[FAIL] {classname}.{name} ({duration:.3f}s): {msg}", file=sys.stderr)
        return CaseResult(
            name=name,
            classname=classname,
            status="failed",
            duration=duration,
            message=msg[:1024],
            stacktrace=tb[:4096],
        )


def build_crcr_reports(results: list[CaseResult]) -> tuple[dict, list[dict]]:
    """构造符合 PyTorch CRCR (RFC-0054) 规范的脱敏 test-results 与 failed-tests-detail。"""
    passed = sum(1 for r in results if r.status == "passed")
    failed = sum(1 for r in results if r.status == "failed")
    skipped = sum(1 for r in results if r.status == "skipped")

    summary = {
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "total": len(results),
    }

    failed_details = [
        {
            "name": r.name,
            "classname": r.classname,
            "message": r.message[:1024],
            "stacktrace": r.stacktrace[:4096],
            "duration": r.duration,
        }
        for r in results
        if r.status == "failed"
    ]
    return summary, failed_details


def run_suite(*, require_accelerator: bool) -> tuple[list[CaseResult], dict, list[dict]]:
    import torch

    device_type, device_count = detect_accelerator_backend(torch)
    print(f"Accelerator check: available={device_type != 'cpu' and device_count >= 1}, count={device_count}")

    results: list[CaseResult] = []

    def test_accelerator_available() -> None:
        if require_accelerator:
            assert device_type != "cpu" and device_count >= 1, (
                "Required hardware accelerator is not available"
            )

    results.append(_run_case("test_accelerator_available", test_accelerator_available))

    # 若要求加速卡但未检测到卡，后续算子测试不再回退 CPU
    if require_accelerator and device_type == "cpu":
        summary, failed_details = build_crcr_reports(results)
        return results, summary, failed_details

    device = torch.device(f"{device_type}:0" if device_type != "cpu" else "cpu")

    def test_tensor_transfer_and_elementwise() -> None:
        torch.manual_seed(42)
        cpu_a = torch.randn(256, 256, dtype=torch.float32)
        cpu_b = torch.randn(256, 256, dtype=torch.float32)
        expected = torch.relu(cpu_a * 2.5 + cpu_b)

        dev_a = cpu_a.to(device)
        dev_b = cpu_b.to(device)
        dev_out = torch.relu(dev_a * 2.5 + dev_b)
        _sync_device(torch, device_type)
        actual = dev_out.to("cpu")
        assert torch.allclose(actual, expected, atol=1e-4, rtol=1e-4), (
            f"Elementwise mismatch: max_diff={(actual - expected).abs().max().item():.6f}"
        )

    def test_matmul_fp32_and_low_precision() -> None:
        torch.manual_seed(7)
        a_cpu = torch.randn(1024, 1024, dtype=torch.float32)
        b_cpu = torch.randn(1024, 1024, dtype=torch.float32)
        ref = torch.matmul(a_cpu, b_cpu)

        a_dev = a_cpu.to(device)
        b_dev = b_cpu.to(device)
        out_fp32 = torch.matmul(a_dev, b_dev)
        _sync_device(torch, device_type)
        assert torch.allclose(out_fp32.to("cpu"), ref, atol=1e-2, rtol=1e-2), (
            f"FP32 matmul mismatch: max_diff={(out_fp32.to('cpu') - ref).abs().max().item():.6f}"
        )

        out_low = torch.matmul(a_dev.to(torch.bfloat16), b_dev.to(torch.bfloat16))
        _sync_device(torch, device_type)
        assert torch.isfinite(out_low.float().to("cpu")).all(), "Low-precision matmul produced non-finite values"

    def test_autograd_mlp_step() -> None:
        torch.manual_seed(123)
        model = torch.nn.Sequential(
            torch.nn.Linear(64, 128),
            torch.nn.GELU(),
            torch.nn.Linear(128, 16),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        x = torch.randn(32, 64, device=device)
        target = torch.randn(32, 16, device=device)

        losses: list[float] = []
        for _ in range(6):
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            loss = torch.nn.functional.mse_loss(pred, target)
            loss.backward()
            optimizer.step()
            _sync_device(torch, device_type)
            val = float(loss.detach().to("cpu").item())
            assert val == val and val < 1e6, f"Invalid loss value: {val}"
            losses.append(val)

        assert losses[-1] < losses[0], f"Expected loss to decrease, got {losses[0]:.4f} -> {losses[-1]:.4f}"

    results.append(_run_case("test_tensor_transfer_and_elementwise", test_tensor_transfer_and_elementwise))
    results.append(_run_case("test_matmul_fp32_and_low_precision", test_matmul_fp32_and_low_precision))
    results.append(_run_case("test_autograd_mlp_step", test_autograd_mlp_step))

    summary, failed_details = build_crcr_reports(results)
    return results, summary, failed_details


def _write_json(path: Optional[str], data: object) -> None:
    if not path:
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="PyTorch 加速设备冒烟测试套件（脱敏版）")
    parser.add_argument(
        "--require-accelerator",
        action="store_true",
        default=False,
        help="要求必须存在硬件加速卡",
    )
    parser.add_argument("--summary-json", default="", help="输出 CRCR test-results JSON 路径")
    parser.add_argument("--failed-detail-json", default="", help="输出 CRCR failed-tests-detail JSON 路径")
    args = parser.parse_args(argv)

    _, summary, failed_details = run_suite(require_accelerator=args.require_accelerator)

    _write_json(args.summary_json, summary)
    _write_json(args.failed_detail_json, failed_details)

    print("=== CRCR Test Summary ===")
    print(json.dumps(summary, ensure_ascii=False))
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
