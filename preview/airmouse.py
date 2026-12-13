import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
import tkinter as tk
from tkinter import filedialog, ttk

import cv2

from mouse import AREA, Cursor
from vision import ADAPTIVE, ALWAYS, GEOMETRY, Fusion
from windows_pointer import WindowsPointer


MODELS = Path(__file__).resolve().parents[1] / "models"


@dataclass(frozen=True)
class Source:
    number: int
    target: int | str
    rotate: bool
    side: str

    @property
    def live(self):
        return isinstance(self.target, int)

    @property
    def name(self):
        return f"摄像头 {self.target}" if self.live else Path(self.target).name


def replace_latest(queue, value):
    try:
        queue.get_nowait()
    except Empty:
        pass
    queue.put_nowait(value)


class CameraWorker:
    def __init__(self):
        self.requests = Queue(maxsize=1)
        self.output = Queue(maxsize=1)
        self.closed = Event()
        self.mode = ADAPTIVE
        Thread(target=self.run, daemon=True).start()

    def run(self):
        fusion = cap = source = None
        deadline = 0.
        try:
            while not self.closed.is_set():
                try:
                    request = self.requests.get(timeout=.08) if cap is None else self.requests.get_nowait()
                except Empty:
                    if cap is None:
                        continue
                else:
                    if cap is not None:
                        cap.release()
                        cap = None
                    source = request
                    if source is None:
                        continue
                    try:
                        if fusion is None:
                            fusion = Fusion(MODELS)
                        cap = cv2.VideoCapture(source.target)
                        if not cap.isOpened():
                            raise OSError(f"无法打开{source.name}")
                        fusion.reset(source.live, source.side)
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        period = 1 / (fps if math.isfinite(fps) and fps > 0 else 30)
                        deadline = monotonic()
                    except Exception as exc:
                        if cap is not None:
                            cap.release()
                        cap = None
                        replace_latest(self.output, (source.number, str(exc), None, monotonic()))
                        continue
                if not source.live and self.closed.wait(max(0., deadline - monotonic())):
                    break
                try:
                    ok, frame = cap.read()
                    if not ok:
                        message = "摄像头未返回画面" if source.live else "视频播放结束"
                        replace_latest(self.output, (source.number, message, None, monotonic()))
                        cap.release()
                        cap = None
                        continue
                    captured = monotonic()
                    result = fusion.process(gray_frame(frame, source.rotate), source.live, self.mode)
                    replace_latest(self.output, (source.number, "", result, captured))
                    deadline = max(deadline + period, monotonic())
                except Exception as exc:
                    replace_latest(self.output, (source.number, f"预览中断 · {exc}", None, monotonic()))
                    cap.release()
                    cap = None
        finally:
            if cap is not None:
                cap.release()


def gray_frame(frame, rotate):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.rotate(gray, cv2.ROTATE_180) if rotate else gray


class Panel:
    def __init__(self, root, pointer):
        self.root = root
        self.cursor = Cursor(pointer)
        self.worker = CameraWorker()
        self.source = None
        self.serial = 0
        self.last_pose = float("-inf")
        root.title("隔空手势鼠标")
        root.geometry(f"{min(1040,root.winfo_screenwidth()-80)}x{min(710,root.winfo_screenheight()-100)}")
        style = ttk.Style(root)
        style.configure("TButton", padding=(9, 6))
        style.configure("Heading.TLabel", font=("Microsoft YaHei UI", 20, "bold"))
        self.camera = tk.StringVar(value="0")
        self.side = tk.StringVar(value="画面右侧")
        self.rotate = tk.BooleanVar(value=False)
        self.mode = tk.StringVar(value=ADAPTIVE)
        self.status = tk.StringVar(value="打开摄像头开始，或用本地视频查看识别效果")
        self.gesture = tk.StringVar(value="等待输入")
        self.metrics = tk.StringVar(value="V5 调用比例  —     视觉处理耗时  —")
        header = ttk.Frame(root, padding=(16, 12))
        header.pack(fill="x")
        ttk.Label(header, text="隔空手势鼠标", style="Heading.TLabel").pack(side="left")
        self.enable = ttk.Button(header, text="启用桌面鼠标", command=self.toggle, state="disabled")
        self.enable.pack(side="right")
        toolbar = ttk.Frame(root, padding=(16, 0, 16, 10))
        toolbar.pack(fill="x")
        ttk.Button(toolbar, text="打开摄像头", command=self.open_camera).pack(side="left")
        ttk.Spinbox(toolbar, from_=0, to=15, width=3, textvariable=self.camera).pack(side="left", padx=(5, 12))
        ttk.Button(toolbar, text="打开视频", command=self.open_video).pack(side="left")
        ttk.Button(toolbar, text="停止", command=self.stop_source).pack(side="left", padx=5)
        ttk.Checkbutton(toolbar, text="旋转 180°", variable=self.rotate, command=self.restart).pack(side="left", padx=6)
        side = ttk.Combobox(toolbar, width=8, state="readonly", textvariable=self.side,
                            values=("画面右侧", "画面左侧"))
        side.pack(side="left", padx=4)
        side.bind("<<ComboboxSelected>>", self.restart)
        modes = ttk.Combobox(toolbar, state="readonly", width=10, textvariable=self.mode,
                             values=(ADAPTIVE, ALWAYS, GEOMETRY))
        modes.pack(side="right")
        modes.bind("<<ComboboxSelected>>", self.set_mode)
        self.display = tk.Label(root, bg="#15232e", fg="#aebec7", text="摄像头 / 视频预览",
                                font=("Microsoft YaHei UI", 16), borderwidth=0)
        self.display.pack(fill="both", expand=True, padx=16)
        footer = ttk.Frame(root, padding=(16, 8))
        footer.pack(fill="x")
        ttk.Label(footer, textvariable=self.gesture, font=("Microsoft YaHei UI", 13, "bold")).pack(side="left")
        ttk.Label(footer, textvariable=self.metrics).pack(side="right")
        ttk.Label(root, textvariable=self.status, padding=(16, 2)).pack(fill="x")
        ttk.Label(root, text="食指移动  ·  短捏点击  ·  连续短捏双击  ·  持续捏合拖拽  ·  Ctrl+Alt+F9 暂停",
                  padding=(16, 2, 16, 11)).pack(fill="x")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _: self.pause())
        root.after(15, self.poll)

    def open_camera(self):
        try:
            index = int(self.camera.get())
            if index < 0:
                raise ValueError
        except ValueError:
            self.status.set("请输入摄像头编号，例如 0 或 1")
            return
        self.open_source(index)

    def open_video(self):
        self.pause()
        path = filedialog.askopenfilename(parent=self.root, title="打开视频",
                     filetypes=[("视频", "*.mp4 *.mkv *.avi *.mov *.webm *.m4v"), ("所有文件", "*.*")])
        if path:
            self.open_source(path)

    def open_source(self, target):
        self.pause()
        self.serial += 1
        self.source = Source(self.serial, target, self.rotate.get(), "right" if self.side.get()=="画面右侧" else "left")
        self.last_pose = float("-inf")
        self.enable.configure(state="disabled")
        self.gesture.set("等待画面")
        self.status.set(f"正在打开 {self.source.name}，首次会加载模型")
        replace_latest(self.worker.requests, self.source)

    def stop_source(self):
        self.pause()
        self.source = None
        self.enable.configure(state="disabled")
        self.display.configure(image="", text="摄像头 / 视频预览")
        self.display.image = None
        self.gesture.set("等待输入")
        self.status.set("已停止预览")
        replace_latest(self.worker.requests, None)

    def restart(self, _event=None):
        if self.source is not None:
            self.open_source(self.source.target)

    def set_mode(self, _event):
        self.worker.mode = self.mode.get()
        self.restart()

    def toggle(self):
        if self.cursor.enabled:
            self.pause()
        elif self.source and self.source.live and monotonic() - self.last_pose < .3:
            try:
                if self.cursor.start():
                    self.enable.configure(text="暂停桌面鼠标")
                    self.status.set("鼠标控制已启用，请张开手指开始")
                else:
                    self.status.set("请先松开实体鼠标按键")
            except OSError as exc:
                self.status.set(str(exc))

    def pause(self):
        self.cursor.stop()
        self.enable.configure(text="启用桌面鼠标")
        self.status.set(self.cursor.reason)

    def close(self):
        try:
            self.cursor.stop()
        finally:
            self.worker.closed.set()
            self.root.destroy()

    def poll(self):
        try:
            now = monotonic()
            key = self.cursor.pointer.get_key
            if (self.cursor.enabled and all(key(k) & 0x8000 for k in (0x11, 0x12, 0x78))):
                self.pause()
            was_enabled = self.cursor.enabled
            self.cursor.watchdog(now)
            if was_enabled and not self.cursor.enabled:
                self.enable.configure(text="启用桌面鼠标")
                self.status.set(self.cursor.reason)
            try:
                number, message, result, captured = self.worker.output.get_nowait()
            except Empty:
                return
            if self.source is None or self.source.number != number:
                return
            if result is None:
                self.pause()
                self.enable.configure(state="disabled")
                self.gesture.set("预览停止")
                self.status.set(message)
                return
            if self.source.live and result.identity is not None and now - captured < .3:
                self.last_pose = now
                self.enable.configure(state="normal")
            elif not self.cursor.enabled:
                self.enable.configure(state="disabled")
            if self.cursor.enabled:
                if now - captured >= .3:
                    self.cursor.lost()
                else:
                    self.cursor.update(now, result.identity, result.point, result.wrist, result.near, result.pinched)
                    if not self.cursor.enabled:
                        self.enable.configure(text="启用桌面鼠标")
                        self.status.set(self.cursor.reason)
            state = ("未定位操作手" if result.identity is None else
                     "捏合" if result.pinched else "接近" if result.near else "松开")
            status = "V5 分数 " + f"{result.score:.2f}" if result.v5_called else "V5 待机"
            self.gesture.set(f"{state}   /   {status}")
            calls, valid = result.counts
            self.metrics.set(f"V5 调用 {calls/max(1,valid):.0%}（{calls}/{valid}）    本帧视觉 {result.elapsed:.1f} ms")
            if not getattr(self.display, "image", None) or not self.source.live:
                self.status.set(f"{self.source.name} · {'启用后可控制桌面' if self.source.live else '预览模式'}")
            self.draw(result.canvas)
        except OSError as exc:
            try:
                self.cursor.stop()
            except OSError:
                pass
            self.enable.configure(text="启用桌面鼠标")
            self.status.set(f"鼠标输入暂不可用 · {exc}")
        finally:
            self.root.after(15, self.poll)

    def draw(self, frame):
        h, w = frame.shape[:2]
        factor = min(max(2, self.display.winfo_width())/w, max(2, self.display.winfo_height())/h, 1.)
        if factor < 1:
            frame = cv2.resize(frame, (max(1, int(w*factor)), max(1, int(h*factor))), interpolation=cv2.INTER_AREA)
        h, w = frame.shape[:2]
        left, top, right, bottom = AREA
        cv2.rectangle(frame, (int(left*w), int(top*h)), (int(right*w), int(bottom*h)), (145, 176, 194), 1, cv2.LINE_AA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = tk.PhotoImage(data=f"P6\n{w} {h}\n255\n".encode() + rgb.tobytes(), format="PPM")
        self.display.configure(image=image, text="")
        self.display.image = image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-video", type=Path)
    parser.add_argument("--rotate-180", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    if args.verify_video:
        cap = cv2.VideoCapture(str(args.verify_video))
        fusion = Fusion(MODELS)
        fusion.reset(False)
        result = None
        try:
            for _ in range(150):
                ok, frame = cap.read()
                if not ok:
                    break
                result = fusion.process(gray_frame(frame, args.rotate_180), False, ADAPTIVE)
        finally:
            cap.release()
        if result is None or result.counts[1] == 0:
            raise SystemExit("No tracked hands in test clip.")
        print(f"V5 calls / tracked frames: {result.counts[0]}/{result.counts[1]}")
        return
    pointer = WindowsPointer()
    root = tk.Tk()
    Panel(root, pointer)
    root.mainloop()


if __name__ == "__main__":
    main()
