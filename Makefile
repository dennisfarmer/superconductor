# SuperConductor graphics
#
#   make            start the page and open it in Safari: http://localhost:9110. Ctrl+C stops it.
#                   Installs what it needs the first time. If it is already running, only opens it.
#   make music      start the local music server with the small model, for live music (press s in the
#                   page). Run it in a second terminal. MODEL=mrt2_base for the big one.
#   make stop       stop the page if it is running somewhere else
#   make test       unit tests and types
#   make docs       rewrite docs/effects.md from the code
#   make thumbnails   new pictures for the overview (key 9); NAME="deep ink" for one. The page has to run
#
#   make PORT=9200 BROWSER="Google Chrome"   another port or browser

PORT ?= 9110
BROWSER ?= Safari
MODEL ?= mrt2_small
SERVER_DIR := ../superconductor_server
URL := http://localhost:$(PORT)
LISTENING := lsof -tiTCP:$(PORT) -sTCP:LISTEN

.PHONY: graphics music stop test thumbnails docs
.DEFAULT_GOAL := graphics

node_modules/.package-lock.json: package-lock.json
	npm install
	@touch $@

graphics: node_modules/.package-lock.json
	@if curl -s $(URL) | grep -q "SuperConductor Graphics"; then \
	  echo "already running at $(URL)"; open -a "$(BROWSER)" $(URL); \
	elif [ -n "$$($(LISTENING))" ]; then \
	  echo "port $(PORT) is used by something else; try make PORT=9200"; exit 1; \
	else \
	  (until curl -s -o /dev/null $(URL); do sleep 0.2; done; open -a "$(BROWSER)" $(URL)) & \
	  exec npx vite --port $(PORT) --strictPort; \
	fi

music:
	$(MAKE) -C $(SERVER_DIR) server MODEL=$(MODEL)

stop:
	@if curl -s $(URL) | grep -q "SuperConductor Graphics"; then kill $$($(LISTENING)) && echo "stopped"; else echo "not running on port $(PORT)"; fi

test: node_modules/.package-lock.json
	npx tsc
	npm test

thumbnails:
	node tools/thumbnails.mjs $(URL) "$(NAME)"

docs:
	node tools/effects-doc.mjs
