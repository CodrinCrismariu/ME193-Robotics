"""Open the self-contained file locally in Chrome and exercise orbit, portrait, time and voice."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
from PIL import Image
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.common.action_chains import ActionChains
from selenium.webdriver.common.by import By
from selenium.webdriver.support.select import Select
from selenium.webdriver.support.ui import WebDriverWait


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument("viewer",type=Path);p.add_argument("out",type=Path);p.add_argument("--driver",type=Path)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    opts=webdriver.ChromeOptions()
    for option in ("--headless=new","--window-size=1040,800","--use-angle=swiftshader","--enable-unsafe-swiftshader",
                   "--autoplay-policy=no-user-gesture-required","--mute-audio","--no-first-run","--disable-background-networking"):
        opts.add_argument(option)
    opts.set_capability("goog:loggingPrefs",{"browser":"ALL"})
    driver=webdriver.Chrome(options=opts,service=Service(str(a.driver)) if a.driver else Service())
    try:
        driver.set_page_load_timeout(110)
        driver.get(a.viewer.resolve().as_uri());wait=WebDriverWait(driver,100)
        wait.until(lambda d:d.execute_script("return document.body.dataset.ready==='true'"))
        canvas=driver.find_element(By.TAG_NAME,"canvas");time.sleep(.7)
        driver.save_screenshot(str(a.out/"browser-full.png"))
        canvas.screenshot(str(a.out/"time-zero.png"))
        Select(driver.find_element(By.ID,"view")).select_by_value("face");time.sleep(.6)
        driver.save_screenshot(str(a.out/"browser-face.png"))
        ActionChains(driver).move_to_element(canvas).click_and_hold().move_by_offset(100,5).release().perform()
        time.sleep(.7);driver.save_screenshot(str(a.out/"browser-orbit.png"))
        Select(driver.find_element(By.ID,"view")).select_by_value("full")
        duration = float(wait.until(lambda d:d.execute_script(
            "const t=document.querySelector('#speech').duration;return Number.isFinite(t)&&t>0?t:false")))
        def seek(seconds):
            driver.execute_script("const s=document.querySelector('#time');s.value=arguments[0];s.dispatchEvent(new Event('input'));",seconds)
        seek(.36*duration)
        driver.execute_async_script("const done=arguments[0];requestAnimationFrame(()=>requestAnimationFrame(done));")
        canvas.screenshot(str(a.out/"time-three.png"))
        x=np.asarray(Image.open(a.out/"time-zero.png").convert("RGB"),dtype=float)
        y=np.asarray(Image.open(a.out/"time-three.png").convert("RGB"),dtype=float)
        motion=float(np.mean(np.max(np.abs(x-y),axis=2)>10))
        assert motion>.006,("model did not visibly deform on seek",motion)
        driver.find_element(By.ID,"play").click()
        wait.until(lambda d:d.execute_script("return document.querySelector('#speech').currentTime>arguments[0]",.41*duration))
        driver.find_element(By.ID,"play").click()
        evidence=driver.execute_script("return {ready:document.body.dataset.ready,frame:document.querySelector('#clock').value,voice:document.querySelector('#speech').currentTime,voiceDuration:document.querySelector('#speech').duration,paused:document.querySelector('#speech').paused,selected:document.querySelector('#view').value,url:location.protocol,requests:performance.getEntriesByType('resource').map(q=>q.name).filter(s=>s.startsWith('http'))}")
        seek(0)
        driver.find_element(By.ID,"play").click()
        WebDriverWait(driver,duration+25).until(lambda d:d.execute_script(
            "const a=document.querySelector('#speech'); return document.querySelector('#play').textContent==='Play' && a.currentTime>=a.duration-.10"))
        evidence["end_voice_seconds"] = float(driver.execute_script("return document.querySelector('#speech').currentTime"))
        driver.find_element(By.ID,"play").click()
        wait.until(lambda d:d.execute_script("const a=document.querySelector('#speech');return !a.paused && a.currentTime>.01 && a.currentTime<.8*a.duration"))
        driver.find_element(By.ID,"play").click()
        evidence["completed_and_replayed"]=True
        evidence["changed_canvas_fraction_on_seek"]=round(motion,4)
        evidence["driver"]=driver.capabilities["browserVersion"]
        evidence["errors"]=[e for e in driver.get_log("browser") if e["level"]=="SEVERE"]
        (a.out/"browser.json").write_text(json.dumps(evidence,indent=2)+"\n",encoding="utf8")
        assert not evidence["errors"] and not evidence["requests"] and evidence["url"]=="file:" and evidence["paused"],evidence
        print(evidence,flush=True)
    finally:
        driver.quit()


if __name__=="__main__":main()
