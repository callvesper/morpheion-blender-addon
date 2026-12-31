# SPDX-License-Identifier: GPL-3.0-or-later
import os
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(root / "build.py"), "--check"], check=True)
with tempfile.TemporaryDirectory() as tmp:
    env = dict(os.environ, BLENDER_USER_SCRIPTS=str(Path(tmp)/"scripts"),
               BLENDER_USER_CONFIG=str(Path(tmp)/"config"), MORPHEION_AGENTKIT_LOG="0")
    for k in ("BLENDER_USER_SCRIPTS", "BLENDER_USER_CONFIG"):
        Path(env[k]).mkdir()
    subprocess.run([env.get("BLENDER", "blender"), "-b", "--factory-startup", "--disable-autoexec",
                    "--python-exit-code", "1", "--python", str(root / "tests/install.py")],
                   env=env, cwd=tmp, check=True)
