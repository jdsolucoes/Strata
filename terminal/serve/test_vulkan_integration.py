"""Unit tests for Vulkan 1.2 backend integration across serve, telemetry, settings, and setup."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parent.parent
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import inkling_kind, server, telemetry
from serve.server_parts import engines
from strata_cli.launch import settings

SAMPLE_VULKANINFO = """\
==========
VULKANINFO
==========

Devices:
========
GPU0:
\tapiVersion         = 1.4.363
\tdriverVersion      = 26.3.1
\tvendorID           = 0x1002
\tdeviceID           = 0x699f
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = AMD Radeon RX 550 / 550 Series (RADV POLARIS12)
\tdriverName         = radv
\tdriverInfo         = Mesa 26.3.1-arch1.3
GPU1:
\tapiVersion         = 1.4.357
\tdriverVersion      = 620.85.2.0
\tvendorID           = 0x10de
\tdeviceID           = 0x2504
\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
\tdeviceName         = NVIDIA GeForce RTX 3060
\tdriverName         = NVIDIA
\tdriverInfo         = 620.85.02
GPU2:
\tapiVersion         = 1.4.300
\tvendorID           = 0x10005
\tdeviceID           = 0x0000
\tdeviceType         = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName         = llvmpipe (LLVM 19.1.7, 256 bits)
\tdriverName         = llvmpipe
\tdriverInfo         = Mesa 26.3.1
"""


class VulkanIntegrationTest(unittest.TestCase):
    def test_parse_vulkaninfo_summary_filters_cpu_and_tracks_vendor_ordinals(self) -> None:
        devs = telemetry.parse_vulkaninfo_summary(SAMPLE_VULKANINFO)
        self.assertEqual(len(devs), 2)
        self.assertEqual(devs[0]["index"], 0)
        self.assertEqual(devs[0]["vendor"], "amd")
        self.assertEqual(devs[0]["vendor_index"], 0)
        self.assertIn("RX 550", devs[0]["name"])
        self.assertEqual(devs[1]["index"], 1)
        self.assertEqual(devs[1]["vendor"], "nvidia")
        self.assertEqual(devs[1]["vendor_index"], 0)
        self.assertIn("RTX 3060", devs[1]["name"])

    def test_vulkan_reader_maps_mixed_vendor_indices(self) -> None:
        devs = telemetry.parse_vulkaninfo_summary(SAMPLE_VULKANINFO)
        with mock.patch.object(telemetry, "gpu_reader") as m_gr, \
             mock.patch.object(telemetry, "monitor_reader") as m_mr, \
             mock.patch.object(telemetry, "_Nvml") as m_nvml:
            telemetry.vulkan_reader(0, devices=devs, for_monitor=True)
            m_mr.assert_called_once_with(0, amd=True)
            telemetry.vulkan_reader(0, devices=devs, for_monitor=False)
            m_gr.assert_called_once_with(0, amd=True)
            telemetry.vulkan_reader(1, devices=devs, for_monitor=True)
            m_nvml.assert_called_once_with(0)

    def test_child_env_and_card_note_skip_cuda_for_vulkan(self) -> None:
        cfg = {"backend": "vulkan", "gpu": [1], "args": ["--native", "m.strata"]}
        with mock.patch.dict("os.environ", {}, clear=True):
            env = server.child_env(cfg)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", env)
        self.assertNotIn("CUDA_DEVICE_ORDER", env)
        self.assertIsNone(engines.card_note(cfg, {"CUDA_VISIBLE_DEVICES": "1"}))

    def test_inkling_engine_args_propagates_vulkan_gpu_and_skips_layer_split(self) -> None:
        cfg = {
            "backend": "vulkan",
            "gpu": [0],
            "drafting": "off",
            "args": ["--native", "m.strata", "--kv", "fp8"],
        }
        args = inkling_kind.engine_args(cfg, exe=None, announce=False)
        self.assertIn("--gpu", args)
        self.assertEqual(args[args.index("--gpu") + 1], "0")
        self.assertNotIn("--layer-split", args)

    def test_inkling_kv_modes_clamps_int_kv_on_vulkan(self) -> None:
        self.assertEqual(settings.inkling_kv_modes("vulkan"), ("fp16", "fp8"))
        self.assertEqual(settings.safe_inkling_kv("k8v4", "vulkan"), ("fp8", True))
        self.assertEqual(settings.safe_inkling_kv("k8v8", "vulkan"), ("fp8", True))
        self.assertEqual(settings.safe_inkling_kv("fp8", "vulkan"), ("fp8", False))
        self.assertEqual(settings.safe_inkling_kv("fp16", "vulkan"), ("fp16", False))


if __name__ == "__main__":
    unittest.main()
