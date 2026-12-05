# Report

- `main.tex` — **the whole report in one file**: shared Introduction, then Chapter 1 (Raihana), Chapter 2 (Abdulrahman)
  and Chapter 3 (Zainab). Each part starts with a `%%%` banner comment such as `%% CHAPTER 2: ABDULRAHMAN ALSHARIF`.
  Write your chapter directly in `main.tex` between your banner and its `%% END OF` line. Do not create separate section files.
- `styles/ibu-thesis.sty` — course style file (do not edit).
- `references.bib` — shared BibTeX file, already used by `main.tex` (`\bibliography{references}`). Add your entries here and cite them with `\cite{key}`.
- `figures/` — plots and diagrams for the report.


Easiest workflow: upload this folder to **Overleaf**, share the Overleaf project with the group, and copy final figures back here.
Build file outputs (`.aux`, `.pdf`, …) are git-ignored.

To avoid conflicts in the single file: pull before you start, only edit inside your own chapter, and push soon after you finish.
