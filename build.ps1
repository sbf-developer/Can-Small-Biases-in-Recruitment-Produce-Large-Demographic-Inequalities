# Build PDF from LaTeX source
# Requires MiKTeX or TeX Live (pdflatex + bibtex)

Set-Location $PSScriptRoot

Write-Host "Running simulations..."
python simulation.py --runs 40

Write-Host "Compiling LaTeX..."
pdflatex -interaction=nonstopmode paper.tex | Out-Null
bibtex paper | Out-Null
pdflatex -interaction=nonstopmode paper.tex | Out-Null
pdflatex -interaction=nonstopmode paper.tex | Out-Null

if (Test-Path "paper.pdf") {
    Write-Host "Success: paper.pdf"
} else {
    Write-Host "PDF compilation failed. Install MiKTeX: winget install MiKTeX.MiKTeX"
    exit 1
}
