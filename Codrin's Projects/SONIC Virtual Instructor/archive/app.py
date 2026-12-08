"""Desktop prompt window for the local simulated instructor."""
from pathlib import Path
import os
import subprocess
import sys
import threading
from queue import Empty, Queue
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk


def open_file(path):
    if sys.platform=="win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform=="darwin" else "xdg-open",str(path)])


def main():
    window=tk.Tk()
    window.title("Virtual robotics instructor")
    panel=ttk.Frame(window,padding=18)
    panel.grid(sticky="nsew")
    window.columnconfigure(0,weight=1)
    panel.columnconfigure(0,weight=1)
    ttk.Label(panel,text="Give the instructor a prompt",font=("Segoe UI",16,"bold")).grid(row=0,column=0,sticky="w")
    prompt=tk.StringVar(value="Explain how feedback control works.")
    entry=ttk.Entry(panel,textvariable=prompt,width=76,font=("Segoe UI",11))
    entry.grid(row=1,column=0,sticky="ew",pady=9)
    status=tk.StringVar(value="Ready")
    info=ttk.Label(panel,textvariable=status,wraplength=700)
    info.grid(row=3,column=0,sticky="w",pady=8)
    preview=ttk.Label(panel)
    preview.grid(row=4,column=0)
    bus=Queue()
    state={"instructor":None,"clip":None}

    from human_base.runtime import CHARACTERS, QUALITIES, installed, selected_character
    selected_default=selected_character()
    names=tuple(name for name,code in CHARACTERS.items() if code!="vincent" or installed())
    choice=tk.StringVar(value=next(name for name,code in CHARACTERS.items() if code==selected_default))
    quality=tk.StringVar(value="quick")

    def submit(event=None):
        if button.instate(["disabled"]) or not prompt.get().strip():
            return
        instruction=prompt.get().strip()
        selected=CHARACTERS[choice.get()]
        render_quality=quality.get()
        button.state(["disabled"])
        replay.state(["disabled"])
        status.set("Loading models")
        def work():
            try:
                from demo import run
                from engine import Instructor
                if state["instructor"] is None:
                    state["instructor"]=Instructor()
                loc,result=run(state["instructor"],instruction,avatar_style=selected,quality=render_quality,
                               progress=lambda v:bus.put(("progress",v)))
                bus.put(("result",(loc,result)))
            except Exception as exc:
                bus.put(("error",str(exc)))
        threading.Thread(target=work,daemon=True).start()

    def pump():
        try:
            while True:
                kind,data=bus.get_nowait()
                if kind=="progress":
                    status.set(data)
                elif kind=="result":
                    loc,result=data
                    status.set(result["reply"])
                    with Image.open(loc/result["preview"]) as im:
                        im.thumbnail((706,430))
                        preview.image=ImageTk.PhotoImage(im)
                    preview.configure(image=preview.image)
                    state["clip"]=loc/result["video"]
                    button.state(["!disabled"])
                    replay.state(["!disabled"])
                    open_file(state["clip"])
                else:
                    status.set(data)
                    button.state(["!disabled"])
        except Empty:
            pass
        window.after(100,pump)

    actions=ttk.Frame(panel)
    actions.grid(row=2,column=0,sticky="w")
    button=ttk.Button(actions,text="Generate and play",command=submit)
    button.pack(side="left")
    replay=ttk.Button(actions,text="Replay",command=lambda:open_file(state["clip"]))
    replay.pack(side="left",padx=6)
    ttk.Label(actions,text="Character").pack(side="left",padx=(16,4))
    character_menu=ttk.Combobox(actions,textvariable=choice,values=names,state="readonly",width=22)
    character_menu.pack(side="left")
    ttk.Label(actions,text="Render quality").pack(side="left",padx=(12,4))
    quality_menu=ttk.Combobox(actions,textvariable=quality,values=tuple(QUALITIES),width=6)
    quality_menu.pack(side="left")
    def sync_quality(event=None):
        quality_menu.configure(state="readonly" if CHARACTERS[choice.get()]=="vincent" else "disabled")
    character_menu.bind("<<ComboboxSelected>>",sync_quality)
    sync_quality()
    replay.state(["disabled"])
    entry.bind("<Return>",submit)
    entry.focus()
    pump()
    window.mainloop()


if __name__=="__main__":
    main()

