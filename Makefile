.PHONY: test reproduce paper clean

test:
	uv run --with pytest pytest -v

reproduce:
	uv run python experiments/run_studies.py
	uv run --with matplotlib --with numpy python experiments/generate_figures.py

paper: reproduce
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && cp main.pdf rumigate_paper.pdf
	cd paper && tar -czf arxiv_bundle.tar.gz main.tex references.bib main.bbl figures/*.pdf

clean:
	rm -f paper/*.aux paper/*.log paper/*.out paper/*.blg paper/*.toc paper/main.pdf
