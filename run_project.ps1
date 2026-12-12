# =============================================================
# run_project.ps1 : exécute tout le projet de A à Z
# Utilisation (PowerShell, dans le dossier du projet) :
#     .\run_project.ps1
# =============================================================
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# 1. Environnement virtuel
if (-not (Test-Path ".venv")) {
    Write-Host "Création de l'environnement virtuel .venv ..."
    python -m venv .venv
}
$python = ".\.venv\Scripts\python.exe"

# 2. Bibliothèques (pip ou uv selon ce qui est disponible)
Write-Host "Installation des bibliothèques ..."
if (Get-Command uv -ErrorAction SilentlyContinue) {
    uv pip install --python $python -r requirements-dev.txt
} else {
    & $python -m pip install -r requirements-dev.txt
}

# 3. Dataset IMDb (téléchargement + extraction des avis étiquetés uniquement)
$archive = "data\raw\aclImdb_v1.tar.gz"
if (-not (Test-Path "data\raw\aclImdb\train\pos")) {
    if (-not (Test-Path $archive)) {
        Write-Host "Téléchargement du dataset IMDb (84 Mo) ..."
        Invoke-WebRequest "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz" -OutFile $archive
    }
    Write-Host "Extraction (train/test pos/neg seulement) ..."
    tar -xzf $archive -C data\raw --exclude="aclImdb/train/unsup" --exclude="*.feat" --exclude="*urls_unsup.txt"
}

# 4. Exécution des 5 notebooks dans l'ordre
$notebooks = @("01_data_exploration", "02_spacy_pipeline", "03_nltk_pipeline",
               "04_excel_data_analysis", "05_sentiment_classification")
foreach ($nb in $notebooks) {
    Write-Host "Exécution de $nb ..."
    & $python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 "notebooks\$nb.ipynb"
}

# 5. Tests
& $python -m pytest tests -q

Write-Host ""
Write-Host "Terminé. Pour lancer l'application :"
Write-Host "    .\.venv\Scripts\streamlit.exe run app\streamlit_app.py"
