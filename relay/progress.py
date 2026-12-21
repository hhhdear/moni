"""轻量终端进度条，不依赖第三方库。TTY 下原地刷新，重定向时逐行输出。"""

import shutil
import sys
import time


def duration(seconds):
    seconds = int(max(0, seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


class Progress:
    def __init__(self, total, label="", stream=None, width=24, enabled=True):
        self.total = max(1, int(total))
        self.label = label
        self.stream = stream or sys.stdout
        self.width = width
        self.enabled = enabled
        self.done = 0
        self.start = time.monotonic()
        self.tty = bool(getattr(self.stream, "isatty", lambda: False)())

    def write(self, text, newline=True):
        if self.tty:
            width = max(40, shutil.get_terminal_size((120, 20)).columns - 1)
            self.stream.write("\r" + text[:width].ljust(width))
            if newline:
                self.stream.write("\n")
        else:
            self.stream.write(text + "\n")
        self.stream.flush()

    def line(self, current="", status=""):
        ratio = min(1.0, self.done / self.total)
        filled = int(round(self.width * ratio))
        bar = "#" * filled + "-" * (self.width - filled)
        parts = [f"[{bar}] {self.done}/{self.total} {ratio * 100:5.1f}%"]
        if self.label:
            parts.append(self.label)
        if current:
            parts.append(current)
        if status:
            parts.append(status)
        parts.append(f"elapsed {duration(time.monotonic() - self.start)}")
        return " | ".join(parts)

    def begin(self, current=""):
        if not self.enabled:
            return
        self.write(self.line(current, "running"), newline=False)

    def note(self, current="", status=""):
        if not self.enabled:
            return
        self.write(self.line(current, status), newline=True)

    def advance(self, current="", status="done", detail=""):
        self.done = min(self.total, self.done + 1)
        if not self.enabled:
            return
        text = self.line(current, status)
        if detail:
            text += f" | {detail}"
        self.write(text, newline=True)

    def finish(self, status="finished"):
        if not self.enabled:
            return
        self.write(self.line("", status), newline=True)
