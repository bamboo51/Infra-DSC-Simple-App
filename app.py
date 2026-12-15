import os
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

import numpy as np
from PIL import Image, ImageTk, ImageOps

from model import predict, overlay, COLORS

NAMES = {1: "Crack", 2: "Pothole"}
items = []  # each: {"name", "input": Image, "mask": ndarray, "stats": {cls: %}}
jobs = queue.Queue()
errors = []
busy = False

def stats(mask):
    return {cls: float((mask==cls).mean() * 100) for cls in COLORS}

def open_images():
    paths = filedialog.askopenfilenames(filetypes=[("Images", "*.jpg *.jpeg *.png")])
    for path in paths:
        img = Image.open(path).convert("RGB")
        name = os.path.basename(path)
        items.append({"name": name, "input": img, "output": overlay(img, predict(img))})
        listbox.insert(tk.END, name)
    if paths:
        listbox.selection_clear(0, tk.END)
        listbox.selection_set(tk.END)
        refresh()


def remove_selected():
    sel = listbox.curselection()
    if not sel:
        return
    i = sel[0]
    del items[i]
    listbox.delete(i)
    if items:
        listbox.selection_set(min(i, len(items) - 1))
    refresh()


def save_selected():
    sel = listbox.curselection()
    if not sel:
        return
    item = items[sel[0]]
    stem = os.path.splitext(item["name"])[0]
    path = filedialog.asksaveasfilename(defaultextension=".png",
                                        initialfile=f"result_{stem}.png")
    if path:
        item["output"].save(path)


def show(label, img):
    if img is None:
        label.config(image="")
        label.image = None
        return
    view = img.copy()
    view.thumbnail((500, 500))
    photo = ImageTk.PhotoImage(view)
    label.config(image=photo)
    label.image = photo


def refresh():
    sel = listbox.curselection()
    item = items[sel[0]] if sel else None
    show(in_panel, item["input"] if item else None)
    show(out_panel, item["output"] if item else None)
    state = tk.NORMAL if item else tk.DISABLED
    remove_btn.config(state=state)
    save_btn.config(state=state)


root = tk.Tk()
root.title("Road Damage Detection")

bar = tk.Frame(root)
bar.pack(fill=tk.X, padx=8, pady=8)
tk.Button(bar, text="Open", command=open_images).pack(side=tk.LEFT)
remove_btn = tk.Button(bar, text="Remove", command=remove_selected)
remove_btn.pack(side=tk.LEFT, padx=4)
save_btn = tk.Button(bar, text="Save", command=save_selected)
save_btn.pack(side=tk.LEFT)
tk.Label(bar, text="Red = crack   Blue = pothole").pack(side=tk.RIGHT)

listbox = tk.Listbox(root, width=25, exportselection=False)
listbox.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)
listbox.bind("<<ListboxSelect>>", lambda e: refresh())

in_panel = tk.Label(root)
in_panel.pack(side=tk.LEFT, padx=8)
out_panel = tk.Label(root)
out_panel.pack(side=tk.LEFT, padx=8)

refresh()
root.mainloop()