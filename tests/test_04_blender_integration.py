"""Phase 4 unittest wrapper: launches Blender 5.2 headless to execute tests/blender_integration_tests.py."""

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLENDER_EXE = r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe"
TEST_CHAR = r"D:\2026\character\testCharacter.blend"
SCRIPT = ROOT / "tests" / "blender_integration_tests.py"


class TestBlenderIntegration(unittest.TestCase):
    def test_full_blender_52_integration_suite(self):
        if not os.path.isfile(BLENDER_EXE):
            self.skipTest(f"Blender 5.2 not found at {BLENDER_EXE}")
        if not os.path.isfile(TEST_CHAR):
            self.skipTest(f"Read-only test character not found at {TEST_CHAR}")

        r = subprocess.run(
            [BLENDER_EXE, "-b", TEST_CHAR, "--python-exit-code", "1", "--python", str(SCRIPT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        self.assertEqual(
            r.returncode, 0,
            f"Blender 5.2 integration tests failed (exit {r.returncode}):\n{r.stdout[-4000:]}\n{r.stderr[-2000:]}"
        )
        self.assertIn("ALL BLENDER 5.2 INTEGRATION TESTS PASSED!", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
