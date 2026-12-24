# The SuperConductor graphics engine, on macOS and Windows (Windows needs Node.js, Google Chrome and GNU make)
#
#   make            start the page and open it in Chrome, playing the test song: http://localhost:9110.
#                   Ctrl+C stops it. Installs what it needs the first time. If it already runs in
#                   another terminal, it is restarted in this one.
#   make flux       the same, but straight into FluxDesigner, the editor (key w in the page).
#                   make fluxdesigner does the same
#   make safari     the same in Safari, which holds the sound back until a click or a key (macOS)
#   make music      start the local music server with the small model, for live music (press s in the
#                   page). Run it in a second terminal. MODEL=mrt2_base for the big one. Not on Windows.
#   make stop       stop the page if it is running somewhere else
#   make test       unit tests and types
#   make docs       rewrite docs/effects.md from the code
#   make thumbnails   new pictures for the overview (key 9); NAME="deep ink" for one. The page has to run (macOS)
#
#   make PORT=9200 BROWSER="Firefox"   another port or, on macOS, another browser

PORT ?= 9110
BROWSER ?= chrome
MODEL ?= mrt2_small
SERVER_DIR := ../superconductor_server
URL := http://localhost:$(PORT)

# Windows sets OS=Windows_NT by itself. Make runs commands there in cmd or in Git's sh, so everything
# below is plain `node ...`, which works in both; tools/start.mjs finds the browser.
ifeq ($(OS),Windows_NT)
PLATFORM := windows
else ifeq ($(shell uname -s),Darwin)
PLATFORM := mac
else
PLATFORM := linux
endif

.PHONY: graphics flux fluxdesigner safari music stop test thumbnails docs
.DEFAULT_GOAL := graphics

node_modules/.package-lock.json: package-lock.json
	npm install
	@node -e "const t = new Date(); require('fs').utimesSync('$@', t, t)"

graphics: node_modules/.package-lock.json
	@node tools/start.mjs $(PORT) "$(BROWSER)"

flux fluxdesigner: node_modules/.package-lock.json
	@node tools/start.mjs $(PORT) "$(BROWSER)" fluxdesigner

ifeq ($(PLATFORM),mac)
safari: node_modules/.package-lock.json
	@node tools/start.mjs $(PORT) safari

thumbnails:
	node tools/thumbnails.mjs $(URL) "$(NAME)"
else
safari thumbnails:
	$(error make $@ needs macOS)
endif

ifeq ($(PLATFORM),windows)
music:
	$(error the music server does not run on Windows; run it on a Mac or Linux machine and open $(URL)/?music=live&server=...)
else
music:
	$(MAKE) -C $(SERVER_DIR) server MODEL=$(MODEL)
endif

stop: node_modules/.package-lock.json
	@node tools/start.mjs $(PORT) stop

test: node_modules/.package-lock.json
	npx tsc
	npm test

docs:
	node tools/effects-doc.mjs
