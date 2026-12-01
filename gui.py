# -*- coding: utf-8 -*-
"""Tkinter 图形界面：生成沉金分层图像。"""
from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from PIL import Image

from core import process


OUTPUT_NAMES = ("composite.png", "lineart_binarized.png", "gold_mask.png")


def _path_key(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


class GoldLayerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("沉金分层工具")
        self.root.minsize(700, 480)

        self.src_var = tk.StringVar()
        self.output_dir_var = tk.StringVar()
        self.threshold_var = tk.StringVar(value="140")
        self.mode_var = tk.StringVar(value="all")
        self.aa_var = tk.BooleanVar(value=True)
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False

        self._build_widgets()

    def _build_widgets(self) -> None:
        frame = ttk.Frame(self.root, padding=12)
        frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(4, weight=1)

        ttk.Label(frame, text="输入图片").grid(row=0, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(frame, textvariable=self.src_var).grid(row=0, column=1, sticky="ew", pady=5)
        ttk.Button(frame, text="Browse…", command=self._browse_src).grid(row=0, column=2, padx=(8, 0), pady=5)

        ttk.Label(frame, text="输出目录").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=5)
        ttk.Entry(frame, textvariable=self.output_dir_var).grid(row=1, column=1, sticky="ew", pady=5)
        ttk.Button(frame, text="Browse…", command=self._browse_output_dir).grid(row=1, column=2, padx=(8, 0), pady=5)

        options = ttk.Frame(frame)
        options.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 10))
        ttk.Label(options, text="阈值").grid(row=0, column=0, sticky="w")
        ttk.Spinbox(options, from_=0, to=255, textvariable=self.threshold_var, width=7).grid(
            row=0, column=1, padx=(6, 18), sticky="w"
        )
        ttk.Label(options, text="模式").grid(row=0, column=2, sticky="w")
        ttk.Radiobutton(options, text="all", value="all", variable=self.mode_var).grid(
            row=0, column=3, padx=(6, 2)
        )
        ttk.Radiobutton(options, text="bright", value="bright", variable=self.mode_var).grid(
            row=0, column=4, padx=(2, 18)
        )
        ttk.Checkbutton(options, text="吸纳抗锯齿边缘", variable=self.aa_var).grid(
            row=0, column=5, sticky="w"
        )

        self.start_button = ttk.Button(frame, text="开始", command=self._start)
        self.start_button.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 8))

        ttk.Label(frame, text="日志").grid(row=4, column=0, columnspan=3, sticky="w")
        self.log = ScrolledText(frame, wrap=tk.WORD, height=20, state=tk.NORMAL)
        self.log.grid(row=5, column=0, columnspan=3, sticky="nsew")
        frame.rowconfigure(5, weight=1)

    def _browse_src(self) -> None:
        filename = filedialog.askopenfilename(
            parent=self.root,
            title="选择输入图片",
            filetypes=(
                ("图片文件", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"),
                ("所有文件", "*.*"),
            ),
        )
        if filename:
            self.src_var.set(filename)
            if not self.output_dir_var.get().strip():
                self.output_dir_var.set(str(Path(filename).parent))

    def _browse_output_dir(self) -> None:
        initial = self.output_dir_var.get().strip() or str(Path.cwd())
        directory = filedialog.askdirectory(
            parent=self.root,
            title="选择输出目录",
            initialdir=initial,
            mustexist=True,
        )
        if directory:
            self.output_dir_var.set(directory)

    def _append_log(self, text: str) -> None:
        self.log.insert(tk.END, text + "\n")
        self.log.see(tk.END)

    def _start(self) -> None:
        if self.running:
            return
        try:
            src_text = self.src_var.get().strip()
            if not src_text:
                raise ValueError("请选择输入图片")
            src_path = Path(src_text).expanduser().resolve(strict=True)
            if not src_path.is_file():
                raise ValueError("输入路径不是文件")

            output_text = self.output_dir_var.get().strip()
            if not output_text:
                raise ValueError("请选择输出目录")
            output_dir = Path(output_text).expanduser().resolve(strict=True)
            if not output_dir.is_dir():
                raise ValueError("输出路径不是目录")

            try:
                threshold = int(self.threshold_var.get())
            except ValueError as exc:
                raise ValueError("阈值必须是 0 到 255 之间的整数") from exc
            if not 0 <= threshold <= 255:
                raise ValueError("阈值必须是 0 到 255 之间的整数")

            output_paths = tuple(output_dir / name for name in OUTPUT_NAMES)
            if any(_path_key(src_path) == _path_key(path) for path in output_paths):
                raise ValueError("输入图片与输出文件重名，拒绝覆盖输入图片")
        except Exception as exc:
            messagebox.showerror("无法开始处理", str(exc), parent=self.root)
            return

        existing = [path.name for path in output_paths if path.exists()]
        if existing:
            names = "\n".join(existing)
            confirmed = messagebox.askyesno(
                "确认覆盖",
                f"以下输出文件已存在：\n\n{names}\n\n是否覆盖？",
                parent=self.root,
            )
            if not confirmed:
                self._append_log("已取消：未覆盖现有输出文件。")
                return

        self.running = True
        self.start_button.configure(state=tk.DISABLED)
        self._append_log("开始处理…")

        worker = threading.Thread(
            target=self._worker,
            args=(src_path, output_paths, threshold, self.mode_var.get(), not self.aa_var.get()),
            daemon=True,
        )
        worker.start()
        self.root.after(100, self._poll_result)

    def _worker(
        self,
        src_path: Path,
        output_paths: tuple[Path, Path, Path],
        threshold: int,
        mode: str,
        no_aa: bool,
    ) -> None:
        try:
            composite, lineart_rgb, gold_mask, report = process(
                src_path,
                threshold=threshold,
                mode=mode,
                no_aa=no_aa,
            )
            self.result_queue.put(("report", report))
            for path, image in zip(output_paths, (composite, lineart_rgb, gold_mask)):
                Image.fromarray(image).save(path)
            self.result_queue.put(("success", output_paths))
        except Exception as exc:
            self.result_queue.put(("error", exc))

    def _poll_result(self) -> None:
        while True:
            try:
                kind, payload = self.result_queue.get_nowait()
            except queue.Empty:
                break

            if kind == "report":
                self._append_log(str(payload))
            elif kind == "success":
                paths = payload
                self._append_log("\n已保存：")
                for path in paths:
                    self._append_log(f"  {path}")
                self._finish()
            elif kind == "error":
                self._append_log(f"处理失败：{payload}")
                messagebox.showerror("处理失败", str(payload), parent=self.root)
                self._finish()

        if self.running:
            self.root.after(100, self._poll_result)

    def _finish(self) -> None:
        self.running = False
        self.start_button.configure(state=tk.NORMAL)


def main() -> None:
    root = tk.Tk()
    GoldLayerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
