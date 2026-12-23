# Records the walkthrough. Needs: node server.js running, and playwright.
import json, urllib.request
from playwright.sync_api import sync_playwright
def say(p,t): p.evaluate("t=>{let c=document.getElementById('cap')||document.body.appendChild(Object.assign(document.createElement('div'),{id:'cap'}));c.style.cssText='position:fixed;top:0;left:0;right:0;background:#222;color:#fff;padding:12px;font-size:15px;text-align:center;pointer-events:none';c.textContent=t}",t); p.wait_for_timeout(4500)
def join(n): urllib.request.urlopen('http://localhost:3000/api/join',json.dumps({'slot':'9:30 pm','user':f'demo{n}'}).encode())
with sync_playwright() as w:
    b=w.chromium.launch(); c=b.new_context(viewport={'width':450,'height':800},record_video_dir='video/out',record_video_size={'width':450,'height':800}); p=c.new_page(); p.goto('http://localhost:3000')
    say(p,'Swiggy CampusSlots: students share one campus delivery trip. Concept demo.')
    say(p,'Step 1: pick a drop slot.'); p.click('[data-slot="9:30 pm"]')
    p.fill('#budget','100'); p.click('#ask'); say(p,'Step 2: get suggestions within a budget.')
    p.click('[data-n="Masala dosa"]'); p.locator('#total').scroll_into_view_if_needed(); say(p,'Step 3: add food to your own cart.')
    p.evaluate('scrollTo(0,0)')
    for i in range(1,6): join(i); p.wait_for_timeout(1700)
    say(p,'Step 4: as others join, each fee falls.')
    p.evaluate("document.getElementById('cap').remove()"); p.screenshot(path='video/screen.png')
    p.click('#pay'); say(p,'Step 5: confirm and track the drop.'); say(p,'One trip, many orders.')
    c.close(); b.close()
