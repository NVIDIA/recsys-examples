# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import runpy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


class TorchRecVersionTest(unittest.TestCase):
    def test_minimum_version(self):
        # Load the check without running the training build's pip commands.
        env = {
            "DYNAMICEMB_CPU_ONLY": "1",
            "DYNAMICEMB_BUILD_INFERENCE": "1",
            "DEMB_ARCHS": "80",
        }
        setup = Path(__file__).resolve().parents[1] / "setup.py"
        with patch.dict(os.environ, env), patch.object(torch.version, "cuda", None):
            with patch("setuptools.setup"):
                check_version = runpy.run_path(str(setup))["check_torchrec_version"]

        torchrec = SimpleNamespace(__version__="1.1.9")
        with patch.dict(sys.modules, torchrec=torchrec):
            with self.assertRaisesRegex(RuntimeError, "version >= 1.2.0 is required"):
                check_version()
            for version in ("1.2.0", "1.9.0", "1.10.0", "1.10.0+local"):
                with self.subTest(version=version):
                    torchrec.__version__ = version
                    check_version()
