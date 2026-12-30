PY ?= python3

.PHONY: install test data us india us-stocks synthetic headline crashes rebound paper all refresh

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

data:              ## download NIFTY 500 + US large-cap daily prices (Yahoo Finance)
	$(PY) scripts/download_data.py --market both

us:                ## US factor-level study on Ken French data (no download needed)
	$(PY) scripts/run_us.py

india:             ## India stock-level study (needs `make data`)
	$(PY) scripts/run_stocks.py --market india

us-stocks:         ## US stock-level study (needs `make data`)
	$(PY) scripts/run_stocks.py --market us

synthetic:         ## engine dry run on a simulated market with planted momentum
	$(PY) scripts/run_stocks.py --market synthetic --quick

crashes:           ## India vs US momentum crash anatomy (needs `make data`)
	$(PY) scripts/run_crashes.py

rebound:           ## rebound-aware momentum strategies (needs `make data`)
	$(PY) scripts/run_rebound.py

headline:
	$(PY) scripts/make_headline.py

paper:             ## research note -> paper/research_note.pdf (needs pandoc + a LaTeX install)
	cd paper && pandoc research_note.md -o research_note.pdf --resource-path=.:.. \
		--pdf-engine=pdflatex -V documentclass=article -V fontsize=11pt \
		-V geometry:margin=1in -M author-meta="Priyanka Banik" -H preamble.tex

all: test us data india us-stocks crashes rebound headline

refresh:           ## weekly refresh: new prices -> India + US stock studies -> chart -> README
	$(PY) scripts/download_data.py --market both
	$(PY) scripts/run_stocks.py --market india
	$(PY) scripts/run_stocks.py --market us
	$(PY) scripts/run_crashes.py
	$(PY) scripts/run_rebound.py
	$(PY) scripts/make_headline.py
	$(PY) scripts/update_readme.py
