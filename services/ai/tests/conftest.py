import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))

# never read or write the real Windows Credential Manager / OS keychain from tests
os.environ["NOTETAKER_SECRETS"] = "file"
for _name in ("DEEPGRAM_API_KEY", "ANTHROPIC_API_KEY", "HUGGINGFACE_TOKEN", "OPENAI_API_KEY"):
    os.environ.pop(_name, None)
