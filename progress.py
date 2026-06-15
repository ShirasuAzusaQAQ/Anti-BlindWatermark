from __future__ import annotations

import shutil
import sys
import time


class ProgressBar:
    def __init__(self, total: int, label: str = "Processing") -> None:
        self.total = max(1, int(total))
        self.label = label
        self.current = 0
        self.started_at = time.monotonic()
        self.width = max(16, min(40, shutil.get_terminal_size((80, 20)).columns - 38))
        self.enabled = sys.stderr.isatty()

    def update(self, value: int, label: str | None = None) -> None:
        self.current = max(0, min(self.total, int(value)))
        if label is not None:
            self.label = label
        self._render(done=False)

    def finish(self, label: str | None = None) -> None:
        self.current = self.total
        if label is not None:
            self.label = label
        self._render(done=True)

    def _render(self, done: bool) -> None:
        percent = self.current / self.total
        filled = min(self.width, int(round(self.width * percent)))
        bar = "=" * filled + ">" + " " * max(0, self.width - filled - 1)
        elapsed = max(0.0, time.monotonic() - self.started_at)
        line = f"==> {self.label} [{bar}] {percent * 100:6.2f}% ({self.current}/{self.total}) {elapsed:5.1f}s"

        if self.enabled:
            sys.stderr.write("\r" + line)
            if done:
                sys.stderr.write("\n")
            sys.stderr.flush()
        elif done or self.current == 0:
            print(line, file=sys.stderr)
