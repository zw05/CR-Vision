"""Desktop calibration and review for saved CR-Vision recordings."""
import json
from pathlib import Path
from queue import Queue
from threading import Thread
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

from PIL import Image, ImageTk

from data_pipeline.decks import HOG, deck_id
from data_pipeline.importer import normalize
from vision.extract import open_video, saved_session, timeline
from vision.scan import HUDReader, REGIONS, accept, boxes, profile_path, reference, scan


def frame_at(video, ms):
    with open_video(video) as container:
        if ms and container.start_time is not None:
            try:
                container.seek(container.start_time + ms * 1000)
            except (OSError, ValueError):
                # Some browser recordings have no seek index.
                with open_video(video) as reopened:
                    return decode_to(reopened, ms)
        return decode_to(container, ms)


def decode_to(container, ms):
    for time, frame in timeline(container):
        if time >= ms:
            return time, frame.to_image()
    raise ValueError("No frame at that time. Try an earlier point.")


def describe(sample):
    def value(field):
        return str(field["value"]) if field["value"] is not None else "?"
    hand = "  /  ".join(value(f) for f in sample["hand"])
    return f"{hand}\nNext: {value(sample['next_card'])}     Elixir: {value(sample['elixir'])}"


class Studio:
    def __init__(self, window, root):
        self.window, self.root = window, root
        window.title("CR-Vision  ·  Local video analysis")
        window.geometry("1050x720")
        window.minsize(790, 640)
        window.report_callback_exception = lambda _, e, tb: messagebox.showerror("Check input", str(e))
        self.image = self.start = None
        header = ttk.Frame(window, padding=10)
        header.pack(fill="x")
        ttk.Label(header, text="Saved match").pack(side="left")
        self.sessions = ttk.Combobox(header, state="readonly")
        self.sessions.pack(side="left", expand=True, fill="x", padx=8)
        self.sessions.bind("<<ComboboxSelected>>", self.load)
        ttk.Button(header, text="Refresh", command=self.refresh).pack(side="right")
        self.status = ttk.Label(window, text="", padding=10, wraplength=770)
        self.status.pack(side="bottom", fill="x")
        side = ttk.Frame(window, padding=10)
        side.pack(side="right", fill="y")
        self.canvas = tk.Canvas(window, bg="#111a26", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self.draw)
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<ButtonRelease-1>", self.release)

        def title(text):
            ttk.Label(side, text=text, font=("Segoe UI", 11, "bold")).pack(anchor="w", pady=(7, 3))

        def row():
            group = ttk.Frame(side)
            group.pack(fill="x", pady=3)
            return group

        title("1   Find a clear frame")
        line = row()
        self.seconds = tk.StringVar(value="0")
        ttk.Spinbox(line, from_=0, to=86400, increment=1, textvariable=self.seconds,
                    width=9).pack(side="left")
        ttk.Button(line, text="Go to seconds", command=self.seek).pack(side="left", padx=6)
        self.zoom = tk.BooleanVar()
        ttk.Checkbutton(side, text="Enlarge bottom 35%", variable=self.zoom, command=self.draw).pack(anchor="w")
        title("2   Map the display")
        ttk.Label(side, text="Drag around each card's inner art, then\nthe full meter. Click each meter color.").pack(anchor="w")
        self.region = ttk.Combobox(side, state="readonly", values=(*REGIONS, "Filled", "Empty"))
        self.region.pack(fill="x", pady=4)
        self.region.current(0)
        self.coverage = ttk.Label(side, wraplength=275)
        self.coverage.pack(anchor="w")
        title("3   Teach the eight cards")
        line = row()
        self.slot = ttk.Combobox(line, state="readonly", values=REGIONS[:5], width=7)
        self.slot.current(0)
        self.slot.pack(side="left")
        self.card = ttk.Combobox(line, state="readonly", width=21)
        self.card.pack(side="right")
        line = row()
        ttk.Button(line, text="Add reference", command=self.add).pack(side="left")
        ttk.Button(line, text="Undo last for card", command=self.undo).pack(side="right")
        line = row()
        ttk.Button(line, text="Read frame", command=self.preview).pack(side="left")
        ttk.Button(line, text="Scan match", command=self.analyze).pack(side="right")
        title("4   Verify proposed plays")
        self.runs = ttk.Combobox(side, state="readonly", width=35)
        self.runs.pack(fill="x")
        self.runs.bind("<<ComboboxSelected>>", self.review)
        self.events = ttk.Combobox(side, state="readonly")
        self.events.pack(fill="x", pady=4)
        self.events.bind("<<ComboboxSelected>>", self.show_event)
        line = row()
        ttk.Button(line, text="Before", command=self.show_event).pack(side="left")
        ttk.Button(line, text="After", command=lambda: self.show_event(after=True)).pack(side="right")
        line = row()
        ttk.Button(line, text="Confirm play", command=self.confirm).pack(side="left")
        ttk.Button(line, text="Next play", command=self.advance).pack(side="right")
        ttk.Button(side, text="Copy review IDs", command=self.copy_ids).pack(fill="x", pady=3)
        self.refresh()

    def refresh(self):
        self.files = sorted((self.root / "annotations").glob("*.json"),
                            key=lambda p: p.stat().st_mtime, reverse=True)
        self.sessions["values"] = [p.stem for p in self.files]
        if self.files:
            self.sessions.current(0)
            self.load()
        else:
            self.sessions.set("")
            self.image = None
            self.canvas.delete("all")
            for choice in (self.events, self.runs):
                choice.set("")
                choice["values"] = []
            self.status["text"] = "Save a local copy in Gameplay review, then click Refresh."

    def load(self, event=None):
        self.image = self.start = self.profile = None
        self.canvas.delete("all")
        self.coverage["text"] = self.status["text"] = ""
        self.card.set("")
        self.card["values"] = []
        self.session = self.sessions.get()
        self.refresh_runs()
        source, self.video = saved_session(self.root, self.session)
        normalize(source, self.session)
        self.deck = source.get("deck", HOG)
        self.path = profile_path(self.root, self.deck)
        self.profile = json.loads(self.path.read_bytes()) if self.path.exists() else dict(regions={}, templates={})
        self.card["values"] = list(self.deck)
        self.card.current(0)
        self.region.current(0)
        self.update_counts()
        self.seconds.set("0")
        self.seek()

    def seek(self):
        if not self.sessions.get() or not self.profile:
            return
        self.ms, self.image = frame_at(self.video, round(float(self.seconds.get()) * 1000))
        self.events.set("")
        self.status["text"] = f"{self.ms/1000:.3f} s   ·   {deck_id(self.deck)}   ·   Calibration saves automatically."
        self.draw()

    def draw(self, event=None):
        if not self.image:
            return
        w, h = self.image.size
        self.top = int(h * .65) if self.zoom.get() else 0
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.scale = min(width / w, height / (h - self.top))
        self.left = (width - w*self.scale)/2
        self.y0 = (height - (h+self.top)*self.scale)/2
        view = self.image.crop((0, self.top, w, h))
        size = tuple(max(1, round(v*self.scale)) for v in view.size)
        self.photo = ImageTk.PhotoImage(view.resize(size))
        self.canvas.delete("all")
        self.canvas.create_image(width/2, height/2, image=self.photo)
        for name, (a,b,c,d) in self.profile["regions"].items():
            x, y = self.left+a*w*self.scale, self.y0+b*h*self.scale
            self.canvas.create_rectangle(x, y, self.left+c*w*self.scale, self.y0+d*h*self.scale,
                                         outline="#a5f980", width=2)
            self.canvas.create_text(x, y, text=name, anchor="sw", fill="#a5f980")

    def point(self, event):
        w, h = self.image.size
        return max(0, min(w, round((event.x-self.left)/self.scale))), max(
            self.top, min(h, round((event.y-self.y0)/self.scale)))

    def press(self, event):
        if self.image:
            self.start = self.point(event)

    def drag(self, event):
        if self.start:
            self.canvas.delete("drag")
            x, y = self.start
            self.canvas.create_rectangle(self.left+x*self.scale, self.y0+y*self.scale,
                                         event.x, event.y, outline="white", tags="drag")

    def release(self, event):
        if not self.start:
            return
        x, y = self.start
        self.start = None
        w, h = self.image.size
        name = self.region.get()
        if name in REGIONS:
            u, v = self.point(event)
            if min(abs(x-u), abs(y-v)) < 3:
                raise ValueError("Drag a rectangle on the video.")
            self.profile["regions"][name] = [min(x,u)/w, min(y,v)/h, max(x,u)/w, max(y,v)/h]
        else:
            self.profile[name.lower()] = self.image.getpixel((min(x,w-1), min(y,h-1)))
        self.region.current((self.region.current()+1) % 8)
        self.save()
        self.draw()

    def update_counts(self):
        counts = self.profile["templates"]
        colors = sum(k in self.profile for k in ("filled", "empty"))
        self.coverage["text"] = (f"{len(self.profile['regions'])}/6 regions   ·   {colors}/2 colors   ·   "
                                 f"{sum(bool(counts.get(k)) for k in self.deck)}/8 cards")

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.profile), encoding="utf8")
        tmp.replace(self.path)
        self.update_counts()

    def add(self):
        if not self.image:
            return
        area = boxes(self.profile, self.image.size)[self.slot.current()]
        ref = reference(self.image.crop(area))
        self.profile["templates"].setdefault(self.card.get(), []).append(ref)
        self.save()
        self.status["text"] = f"Added {self.slot.get()} as {self.card.get()} at {self.ms/1000:.3f} s."

    def undo(self):
        if not self.image:
            return
        refs = self.profile["templates"].get(self.card.get())
        if refs:
            refs.pop()
            self.save()
            self.status["text"] = f"{len(refs)} references left for {self.card.get()}."

    def preview(self):
        if self.image:
            reading = HUDReader(self.profile, self.deck).read(self.image, self.ms)
            self.status["text"] = describe(reading)

    def analyze(self):
        if not self.image:
            return
        HUDReader(self.profile, self.deck)
        boxes(self.profile, self.image.size)
        popup = tk.Toplevel(self.window)
        popup.title("Scanning locally")
        popup.transient(self.window)
        popup.grab_set()
        popup.protocol("WM_DELETE_WINDOW", lambda: None)
        label = ttk.Label(popup, text="Starting…", padding=25)
        label.pack()
        messages = Queue()

        def run():
            try:
                result = scan(self.root, self.session, lambda ms, n: messages.put(f"{ms/1000:.1f} s   ·   {n} plays"))
                messages.put(result)
            except Exception as exc:
                messages.put(exc)

        def poll():
            while not messages.empty():
                item = messages.get()
                if isinstance(item, str):
                    label["text"] = item
                    continue
                popup.destroy()
                if isinstance(item, Exception):
                    raise item
                self.refresh_runs()
                self.runs.set(item.name)
                self.review()
                return
            self.window.after(150, poll)

        Thread(target=run, daemon=True).start()
        poll()

    def refresh_runs(self):
        self.run_dir = self.root / "vision_runs" / self.session
        runs = sorted(self.run_dir.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        self.runs["values"] = [p.parent.name for p in runs]
        self.runs.set("")
        self.events["values"] = []
        self.events.set("")

    def review(self, event=None):
        self.folder = self.run_dir / self.runs.get()
        info = json.loads((self.folder / "manifest.json").read_bytes())
        self.frames = info["frames"]
        self.events["values"] = [f"{f['action_ms']/1000:.2f}s · {f['action']}" for f in self.frames]
        self.events.set("")
        if self.frames:
            self.events.current(0)
            self.show_event()
        else:
            self.status["text"] = (f"No plays detected. {info['complete']}/{info['samples']} complete readings. "
                                   "Check the regions, references and meter colors.")

    def show_event(self, event=None, after=False):
        if self.events.current() < 0:
            return
        frame = self.frames[self.events.current()]
        row = frame["row"]
        suffix = ".after.png" if after else ".png"
        with Image.open(self.folder / f"{row}{suffix}") as image:
            self.image = image.convert("RGB")
        self.ms = frame["after_ms" if after else "frame_ms"]
        self.seconds.set(str(self.ms/1000))
        sample = json.loads((self.folder / f"{row}.candidate.json").read_bytes())
        state = "Confirmed" if (self.folder / f"{row}.json").exists() else "Pending"
        header = "AFTER" if after else "BEFORE"
        self.status["text"] = (f"{header} · {state} · {row}/{len(self.frames)} · {frame['action']} from slot {frame['slot']} "
                               f"at {frame['action_ms']/1000:.3f} s · score {frame['confidence']:.2f}\n"
                               + ("Review the rotation and spend. Only the earlier readings enter training."
                                  if after else describe(sample)))
        self.draw()

    def advance(self):
        if self.runs.get() and self.frames:
            self.events.current((self.events.current()+1) % len(self.frames))
            self.show_event()

    def confirm(self):
        if self.events.current() < 0:
            return
        row = self.events.current()+1
        if (self.folder / f"{row}.json").exists():
            return
        sample = json.loads((self.folder / f"{row}.candidate.json").read_bytes())
        deck = json.loads((self.folder / "annotations.json").read_bytes())["deck"]
        costs = None
        if any(deck[s["value"]] == "variable" for s in sample["hand"]):
            self.show_event()
            text = simpledialog.askstring("Verify costs", "Enter four visible costs left to right, separated by spaces.")
            if text is None:
                return
            costs = [int(x) for x in text.split()]
        accept(self.folder, row, costs)
        self.show_event()

    def copy_ids(self):
        if self.runs.get():
            self.window.clipboard_clear()
            self.window.clipboard_append(f'"match_id":"{self.session}","vision_run":"{self.runs.get()}"')
            self.status["text"] = "Copied both fields for your reviewed.json entry."


if __name__ == "__main__":
    app = tk.Tk()
    Studio(app, Path("local_data"))
    app.mainloop()
