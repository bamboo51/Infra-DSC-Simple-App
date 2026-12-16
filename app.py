import os
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from PIL import Image, ImageOps, ImageTk

from model import default_pipeline

BG = "#2b2b2b"


class App:
    def __init__(self, root, pipeline):
        self.root, self.pipeline = root, pipeline
        self.items = []
        self.jobs = queue.Queue()
        self.errors = []
        self.busy = False
        self.show_result = tk.BooleanVar(value=True)
        self.alpha = tk.DoubleVar(value=0.5)
        self.show_road = tk.BooleanVar(value=True)
        self._build_ui()
        self._bind_keys()
        self.refresh()
        self._poll()

    # ======================== UI ========================
    def _build_ui(self):
        r = self.root
        r.title("Road Damage Segmentation using SegFormer")
        r.geometry("1100x700")
        r.minsize(700, 450)

        bar = tk.Frame(r)
        bar.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)
        self.open_btn = tk.Button(bar, text="Open...(Ctrl+O)", command=self.open_images)
        self.open_btn.pack(side=tk.LEFT)
        self.remove_btn = tk.Button(
            bar, text="Remove (Del)", command=self.remove_selected
        )
        self.remove_btn.pack(side=tk.LEFT, padx=4)
        self.save_btn = tk.Button(bar, text="Save (Ctrl+S)", command=self.save_selected)
        self.save_btn.pack(side=tk.LEFT)
        self.save_all_btn = tk.Button(bar, text="Save All...", command=self.save_all)
        self.save_all_btn.pack(side=tk.LEFT, padx=4)
        tk.Checkbutton(
            bar,
            text="Show result (Space)",
            variable=self.show_result,
            command=self.render,
            takefocus=0,
        ).pack(side=tk.LEFT, padx=12)
        tk.Checkbutton(
            bar,
            text="Show road (R)",
            variable=self.show_road,
            command=self.render,
            takefocus=0,
        ).pack(side=tk.LEFT)
        tk.Scale(
            bar,
            label="Opacity",
            from_=0,
            to=1,
            resolution=0.05,
            orient=tk.HORIZONTAL,
            variable=self.alpha,
            command=lambda v: self.render(),
            takefocus=0,
            length=150,
        ).pack(side=tk.LEFT)

        legend = tk.Frame(bar)
        legend.pack(side=tk.RIGHT)
        for name, (red, green, blue) in self.pipeline.detector.classes.values():
            tk.Label(legend, bg=f"#{red:02x}{green:02x}{blue:02x}", width=2).pack(
                side=tk.LEFT, padx=(8, 2)
            )
            tk.Label(legend, text=name).pack(side=tk.LEFT)

        status_bar = tk.Frame(r, relief=tk.SUNKEN, bd=1)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
        self.status = tk.Label(status_bar, text="Open images to start", anchor="w")
        self.status.pack(side=tk.LEFT, padx=6)
        self.stats_label = tk.Label(status_bar, anchor="e")
        self.stats_label.pack(side=tk.RIGHT, padx=6)

        self.listbox = tk.Listbox(r, width=28, exportselection=False)
        self.listbox.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.refresh())

        self.view = tk.Frame(r, bg=BG)
        self.view.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.panel = tk.Label(self.view, bg=BG)
        self.panel.place(
            relx=0.5, rely=0.5, anchor="center"
        )  # place(): image never resize the frame
        self.view.bind("<Configure>", self.render)

    def _bind_keys(self):
        self.root.bind("<Control-o>", self.open_images)
        self.root.bind("<Control-s>", self.save_selected)
        self.root.bind("<Delete>", self.remove_selected)
        self.root.bind("<space>", self.toggle_view)
        self.root.bind(
            "<r>",
            lambda e: (self.show_road.set(not self.show_road.get()), self.render()),
        )

    # ======================== Processing ========================
    def open_images(self, event=None):
        if self.busy:
            return
        paths = filedialog.askopenfilenames(
            filetypes=[("Images", "*.jpg *.jpeg *.png")]
        )
        if paths:
            self.start(paths)

    def start(self, paths):
        self.busy = True
        self.refresh()
        threading.Thread(target=self._worker, args=(paths,), daemon=True).start()

    def _worker(self, paths):
        for n, path in enumerate(paths, 1):
            name = os.path.basename(path)
            self.jobs.put(("status", f"Processing {name} ({n}/{len(paths)})..."))
            try:
                img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
                result = self.pipeline(img)
                _ = result.stats
                self.jobs.put(("item", (name, result)))
            except Exception as e:  # noqa: BLE001 - one bad image must not stop the batch
                self.jobs.put(("error", f"{name}: {e}"))
        self.jobs.put(("done", None))

    def _poll(self):
        while not self.jobs.empty():
            kind, data = self.jobs.get()
            if kind == "status":
                self.status.config(text=data)
            elif kind == "item":
                self._add_item(*data)
            elif kind == "error":
                self.errors.append(data)
            elif kind == "done":
                self.busy = False
                self.status.config(text=f"Done, {len(self.items)} image(s)")
                self.refresh()
                if self.errors:
                    messagebox.showerror("Some images failed", "\n".join(self.errors))
                    self.errors.clear()
        self.root.after(100, self._poll)

    def _add_item(self, name, result):
        self.items.append((name, result))
        self.listbox.insert(tk.END, name + ("  ⚠" if result.has_damage else ""))
        self.listbox.selection_clear(0, tk.END)
        self.listbox.selection_set(tk.END)
        self.listbox.see(tk.END)
        self.refresh()

    # ======================== Action ========================
    def current(self):
        sel = self.listbox.curselection()
        return self.items[sel[0]] if sel else None

    def remove_selected(self, event=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        i = sel[0]
        del self.items[i]
        self.listbox.delete(i)
        if self.items:
            self.listbox.selection_set(min(i, len(self.items) - 1))
        self.refresh()

    def save_selected(self, event=None):
        item = self.current()
        if not item:
            return
        name, result = item
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"result_{os.path.splitext(name)[0]}.png",
        )
        if path:
            self._save(result, path)

    def save_all(self, event=None):
        folder = self.items and filedialog.askdirectory()
        if not folder:
            return
        for name, result in self.items:
            # shortcut: same filename from two folders overwrites; add a counter if that happens
            if not self._save(
                result, os.path.join(folder, f"result_{os.path.splitext(name)[0]}.png")
            ):
                return
        self.status.config(text=f"Saved {len(self.items)} result(s) to {folder}")

    def _save(self, result, path):
        stem = os.path.splitext(path)[0]
        try:
            result.render(self.alpha.get()).save(path)
            result.mask_image().save(f"{stem}_mask.png")
            return True
        except OSError as e:
            messagebox.showerror("Save failed", str(e))
            return False

    # ======================== View ========================
    def render(self, event=None):
        item = self.current()
        if item is None:
            self.panel.config(image="")
            self.panel.image = None
            return
        _, result = item
        size = (max(self.view.winfo_width(), 1), max(self.view.winfo_height(), 1))
        if self.show_result.get():
            img = result.render(
                self.alpha.get(), max_size=size, show_road=self.show_road.get()
            )
        else:
            img = result.image.copy()
            img.thumbnail(size)
        photo = ImageTk.PhotoImage(img)
        self.panel.config(image=photo)
        self.panel.image = photo  # keep a reference or Tk shows a blank image

    def refresh(self):
        item = self.current()
        self.remove_btn.config(state=tk.NORMAL if item else tk.DISABLED)
        self.save_btn.config(state=tk.NORMAL if item else tk.DISABLED)
        self.save_all_btn.config(state=tk.NORMAL if self.items else tk.DISABLED)
        self.open_btn.config(state=tk.DISABLED if self.busy else tk.NORMAL)
        where = "of road" if item and item[1].road is not None else "of image"
        self.stats_label.config(
            text="   ".join(f"{k}: {v:.1f}% {where}" for k, v in item[1].stats.items())
            if item
            else ""
        )
        self.render()

    def toggle_view(self, event=None):
        self.show_result.set(not self.show_result.get())
        self.render()


if __name__ == "__main__":
    if (
        "--self-test" in sys.argv
    ):  # used by CI: proves the bundled exe can load and run both models
        try:
            result = default_pipeline()(Image.new("RGB", (640, 480)))
            sys.exit(0 if result.damage.shape == (480, 640) else 1)
        except Exception:  # noqa: BLE001 - any failure must be exit 1, never a dialo
            sys.exit(1)  # no traceback dialog: it would hang CI waiting for a click
    root = tk.Tk()
    App(root, default_pipeline())
    root.mainloop()
