"""Write the three offline demo-backup HTML reports (docs/spec-week4.md §6.5).

Run from the repo root: ``python app/make_backup.py``.
"""

from datetime import datetime, timezone
from pathlib import Path

import core

ROOT = core.ROOT


def main(out_dir: Path = ROOT / "reports" / "demo_backup") -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in (1, 2, 3):
        result = core.analyse(core.PRESETS[i]["inputs"])
        html = core.html_report(result, datetime.now(timezone.utc))
        path = out_dir / f"preset_{i}.html"
        path.write_text(html, encoding="utf-8")
        print(path)
        paths.append(path)
    return paths


if __name__ == "__main__":
    main()
