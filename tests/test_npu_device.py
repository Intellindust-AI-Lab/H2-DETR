"""Device selection regression tests (no accelerator hardware required)."""

import builtins
import os
import sys
import types
import unittest
from unittest import mock

from engine.misc import dist_utils


class DeviceSelectionTests(unittest.TestCase):
    def setUp(self):
        self.state = mock.patch.object(dist_utils, "_explicit_npu", False)
        self.state.start()
        self.addCleanup(self.state.stop)

    def test_non_npu_devices_do_not_import_torch_npu(self):
        original_import = builtins.__import__

        def guarded_import(name, *args, **kwargs):
            if name == "torch_npu":
                raise AssertionError("TorchNPU must not be imported for other devices")
            return original_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded_import):
            for device in (None, "cpu", "cuda:0", "xpu:0"):
                dist_utils.initialize_npu(device)

    def test_missing_torch_npu_has_actionable_error(self):
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            with mock.patch.dict(sys.modules, {"torch_npu": None}):
                with self.assertRaisesRegex(RuntimeError, "torch-npu installation"):
                    dist_utils.initialize_npu("npu:0")

    def test_single_npu_selects_requested_device(self):
        npu = types.SimpleNamespace(
            __name__="torch_npu.npu",
            is_available=lambda: True,
            set_device=mock.Mock(),
            synchronize=mock.Mock(),
        )
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            with mock.patch.dict(sys.modules, {"torch_npu": types.ModuleType("torch_npu")}):
                with mock.patch.object(dist_utils.torch, "npu", npu, create=True):
                    dist_utils.initialize_npu("npu:0")
                    npu.set_device.assert_called_once_with("npu:0")
                    self.assertEqual(dist_utils.current_device(), "npu")
                    dist_utils.sync_time()
                    npu.synchronize.assert_called_once()

    def test_unavailable_npu_fails_clearly(self):
        npu = types.SimpleNamespace(is_available=lambda: False)
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "1"}):
            with mock.patch.dict(sys.modules, {"torch_npu": types.ModuleType("torch_npu")}):
                with mock.patch.object(dist_utils.torch, "npu", npu, create=True):
                    with self.assertRaisesRegex(RuntimeError, "no NPU is available"):
                        dist_utils.initialize_npu("npu:0")

    def test_multi_npu_not_silently_enabled(self):
        with mock.patch.dict(os.environ, {"WORLD_SIZE": "2"}):
            with self.assertRaisesRegex(RuntimeError, "single-NPU"):
                dist_utils.initialize_npu("npu:0")


if __name__ == "__main__":
    unittest.main()
