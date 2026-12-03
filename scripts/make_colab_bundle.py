"""Pack the code into colab/bundle.b64 (base64 of a tar.gz) for pasting into a Colab cell."""
import base64
import io
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = ["src", "configs", "docs/DESIGN.md", "requirements-colab.txt", "scripts/colab_run.sh"]


def keep(ti):
    return None if "__pycache__" in ti.name or ti.name.endswith(".pyc") else ti


buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for it in ITEMS:
        tar.add(os.path.join(ROOT, it), arcname=it, filter=keep)
os.makedirs(os.path.join(ROOT, "colab"), exist_ok=True)
out = os.path.join(ROOT, "colab", "bundle.b64")
b = base64.b64encode(buf.getvalue())
open(out, "wb").write(b)
print(f"{out}: {len(b)} bytes (tar.gz {len(buf.getvalue())} bytes)")
