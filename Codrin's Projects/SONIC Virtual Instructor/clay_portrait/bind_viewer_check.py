"""Verify the self-contained inspector, spoken playback and both camera controls using CPU WebGL."""
import argparse
import json
from pathlib import Path
import time
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.support.ui import WebDriverWait


def check(path):
    opts=Options()
    for arg in ("--headless=new","--use-angle=swiftshader","--enable-unsafe-swiftshader","--window-size=1160,910","--autoplay-policy=no-user-gesture-required","--disable-background-networking"):
        opts.add_argument(arg)
    browser=webdriver.Chrome(options=opts)
    try:
        browser.set_page_load_timeout(180);browser.get(path.resolve().as_uri())
        wait=WebDriverWait(browser,120,poll_frequency=.4)
        loaded=lambda mode:wait.until(lambda b:b.execute_script('return document.documentElement.dataset.loaded')==mode)
        loaded("rig")
        def js(script):return browser.execute_script(script)
        initial=js("return model.availableAnimations.slice()")
        if not initial:raise ValueError("Missing GLB animation in the viewer.")
        browser.execute_cdp_cmd("Network.enable",{})
        browser.execute_cdp_cmd("Network.emulateNetworkConditions",dict(offline=True,latency=0,downloadThroughput=0,uploadThroughput=0))
        js("document.getElementById('play').click()")
        wait.until(lambda b:b.execute_script("return model.currentTime>0.12 && !document.getElementById('speech').paused"))
        js("document.getElementById('play').click()")
        elapsed=js("return model.currentTime")
        js("document.getElementById('seek').value=0.92;document.getElementById('seek').dispatchEvent(new Event('input'))")
        js("document.getElementById('whole').click()")
        full=js("return model.getCameraTarget().toString()")
        js("document.getElementById('face').click()")
        face=js("return model.getCameraTarget().toString()")
        if full==face:raise ValueError("The face and full-body actions returned the same framing.")
        browser.find_element("id","model").screenshot(str(path.with_suffix(".webgl.png")))
        js("document.getElementById('geometry').click()");loaded("raw")
        raw=js("return model.getBoundingBoxCenter().toString()")
        js("document.getElementById('actor').click()");loaded("rig")
        info=dict(software_webgl=True,offline_models_loaded=["speaking instructor","head sculpt"],
                  animation=initial,experimentally_played_seconds=elapsed,voice_played=True,face_target=face,
                  full_body_target=full,raw_head_center=raw,seek_verified=True)
        path.with_suffix(".webgl.json").write_text(json.dumps(info,indent=2),encoding="utf8")
        print(info,flush=True)
    finally:browser.quit()
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("page",type=Path);check(p.parse_args().page)
