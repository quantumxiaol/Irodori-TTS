import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from irodori_server.cli import _load_service_env


class ServiceEnvTest(unittest.TestCase):
    def test_allocator_is_configured_before_the_macos_service_starts(self):
        key = "MallocSpaceEfficient"
        with tempfile.TemporaryDirectory() as dirname:
            env_file = Path(dirname) / ".env"
            for platform, inherited, dotenv, expected, restart in (
                ("darwin", None, None, "1", True),
                ("darwin", None, "0", "0", True),
                ("darwin", "0", "1", "0", False),
                ("darwin", "1", None, "1", False),
                ("linux", None, None, None, False),
            ):
                with self.subTest(platform=platform, inherited=inherited, dotenv=dotenv):
                    env_file.write_text("" if dotenv is None else f"{key}={dotenv}\n")
                    env = {} if inherited is None else {key: inherited}
                    with (
                        patch.dict(os.environ, env, clear=True),
                        patch.object(sys, "platform", platform),
                        patch.object(sys, "argv", ["irodori-tts-server", "--port", "8010"]),
                        patch.object(os, "execv") as execv,
                    ):
                        _load_service_env(env_file)
                        self.assertEqual(os.getenv(key), expected)
                        if restart:
                            execv.assert_called_once_with(
                                sys.executable,
                                [sys.executable, "-m", "irodori_server.cli", "--port", "8010"],
                            )
                        else:
                            execv.assert_not_called()
