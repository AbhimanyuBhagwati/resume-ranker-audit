#!/bin/bash
# Rebuild the figures, the numbers and the PDF from results/. Needs latexmk and a TeX installation.
cd "$(dirname "$0")/.." || exit 1
PYTHONPATH=paper "${PYTHON:-envs/py/bin/python}" paper/figs.py || exit 1
cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=build main.tex > build.log 2>&1 && cp build/main.pdf paper.pdf && echo "paper/paper.pdf written" || { tail -20 build.log; exit 1; }
