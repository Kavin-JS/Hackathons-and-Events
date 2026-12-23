# Swiggy CampusSlots

Scheduled campus gate drops with a shared delivery fee. A prototype for Swiggy's Food for Thought 2.0.

## The idea
**Problem (hypothesis, still to be validated):** small late-night orders feel expensive for students, and several riders reach the same campus gate separately.

**Solution:** students order into a fixed drop slot. Each pays for their own food, the delivery fee is split, and one rider brings the orders to the gate. Unlike a shared group cart, anyone on campus can join a slot.

**Why Swiggy:** potentially more orders per trip, lower delivery cost and more repeat use. A pilot has to prove this.

## What I built
- Mobile-style web app: slot picker, menu, budget suggestions, cart, falling delivery fee and order tracking
- Node.js backend with no dependencies: shared slots and saved demo orders
- Simulated Swiggy Food layer, modelled on Swiggy MCP tools
- Tests for the fee, total and suggestion logic
- 5-slide business case (PPTX and draft PDF)
- Captioned demo video
- Survey form script for campus research

## Run
    node server.js      # then open http://localhost:3000
    node test.js
    node deck/build.js  # needs: npm install pptxgenjs

Opening `docs/index.html` directly runs an offline simulation.

## Folders
- `docs/` web app
- `server.js` backend
- `deck/` business case
- `video/` demo and recording script
- `research/` survey form script and results instructions
- `pending.md` remaining tasks

## GitHub Pages
Settings → Pages → Deploy from a branch → `main`, folder `/docs`. Pages runs the front end only; joining students are simulated in the browser. A published site is public, so get Swiggy's approval first.

## Limitations
Restaurants, prices, fees and joining students are sample data. There is no live Swiggy connection, payment or login. Survey results are not yet collected.

Keep this repository private: the competition requires Swiggy's approval before public sharing.
