"""경기 원본을 제외한 독립 실행형 CLI를 빌드한다."""

import shutil
import tempfile
import zipapp
from pathlib import Path

from sideview import VERSION

base = Path(__file__).resolve().parent
target = base / "dist" / f"sideview-{VERSION}.pyz"
target.parent.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp) / "sideview"
    folder.mkdir()
    for item in (
        "__init__.py",
        "__main__.py",
        "data.py",
        "analysis.py",
        "demo.py",
        "cli.py",
        "render.py",
        "report.css",
    ):
        shutil.copyfile(base / "sideview" / item, folder / item)
    (Path(tmp) / "__main__.py").write_text(
        "from sideview.cli import main\nraise SystemExit(main())\n", encoding="utf8"
    )
    zipapp.create_archive(
        tmp, target, interpreter="/usr/bin/env python3", compressed=True
    )
print(target)
