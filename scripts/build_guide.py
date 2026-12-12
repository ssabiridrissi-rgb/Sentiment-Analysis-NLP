# =============================================================
# build_guide.py : fabrique le guide PDF du projet
#
# Ce script :
#   1. va chercher des extraits de code dans src/, app/, tests/ et notebooks/ ;
#   2. en fait des "captures d'écran" façon éditeur de code (images PNG) ;
#   3. assemble un guide HTML (texte + schémas + captures + figures) ;
#   4. imprime ce HTML en PDF avec le navigateur Edge (via Playwright).
#
# Résultat :
#   docs/Guide_Projet_Sentiment_NLP.pdf
#   docs/images/code/*.png   (les captures, réutilisées dans le README)
#
# Lancement (depuis le dossier du projet) :
#   python scripts/build_guide.py
# =============================================================
import ast
import html
import json
from pathlib import Path

from playwright.sync_api import sync_playwright
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
CODE_IMG = DOCS / "images" / "code"
CODE_IMG.mkdir(parents=True, exist_ok=True)

MAX_LINES = 60   # au-delà, on coupe l'extrait pour qu'il reste lisible


# -------------------------------------------------------------
# 1. Extraire un morceau de code
# -------------------------------------------------------------
def lines_with_comments_above(lines, start):
    """Remonte depuis la ligne `start` (index 0) tant qu'on trouve des commentaires."""
    while start > 0 and lines[start - 1].strip().startswith("#"):
        start -= 1
    return start


def extract_def(file, name, occurrence=1):
    """Renvoie le code de la fonction `name` (avec ses décorateurs et commentaires au-dessus)."""
    source = (ROOT / file).read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    found = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            found += 1
            if found == occurrence:
                first = node.lineno - 1
                if node.decorator_list:
                    first = node.decorator_list[0].lineno - 1
                first = lines_with_comments_above(lines, first)
                return "\n".join(lines[first:node.end_lineno]), first + 1
    raise ValueError(f"Fonction {name} introuvable dans {file}")


def extract_names(file, names):
    """Renvoie les affectations (ex. RANDOM_SEED = 42) et leurs commentaires."""
    source = (ROOT / file).read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source)
    blocks = []
    first_line = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                start = lines_with_comments_above(lines, node.lineno - 1)
                if first_line is None:
                    first_line = start + 1
                blocks.append("\n".join(lines[start:node.end_lineno]))
    return "\n\n".join(blocks), first_line


def extract_between(file, start_marker, end_marker):
    """Renvoie les lignes entre deux repères de texte (le second est exclu)."""
    lines = (ROOT / file).read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if start_marker in l)
    start = lines_with_comments_above(lines, start)
    end = next(i for i, l in enumerate(lines) if i > start and end_marker in l)
    end = lines_with_comments_above(lines, end)
    return "\n".join(lines[start:end]).rstrip(), start + 1


def extract_notebook_cell(file, marker):
    """Renvoie la cellule de code du notebook qui contient `marker`."""
    notebook = json.loads((ROOT / file).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code" and marker in source:
            return source, None
    raise ValueError(f"{marker} introuvable dans {file}")


def shorten(code):
    """Coupe un extrait trop long et l'indique clairement."""
    lines = code.splitlines()
    if len(lines) <= MAX_LINES:
        return code
    return "\n".join(lines[:MAX_LINES]) + "\n    # ... (la suite est dans le fichier)"


# -------------------------------------------------------------
# 2. Transformer un extrait en capture PNG façon éditeur
# -------------------------------------------------------------
FORMATTER = HtmlFormatter(style="one-dark", nowrap=True)
CAPTURE_CSS = """
body { margin: 0; padding: 28px; background: linear-gradient(135deg, #6d5dfc 0%, #22c1c3 100%);
       font-family: 'Cascadia Code', Consolas, monospace; display: inline-block; }
.window { background: #282c34; border-radius: 12px; box-shadow: 0 18px 40px rgba(0,0,0,.35);
          width: 980px; overflow: hidden; }
.bar { display: flex; align-items: center; gap: 8px; padding: 12px 16px; background: #21252b; }
.dot { width: 12px; height: 12px; border-radius: 50%; }
.title { color: #9da5b4; font-size: 13px; margin-left: 12px; font-family: 'Segoe UI', sans-serif; }
pre { margin: 0; padding: 16px 20px 20px 0; font-size: 14px; line-height: 1.5; color: #abb2bf;
      white-space: pre-wrap; word-break: break-word; display: grid; grid-template-columns: 52px 1fr; }
.ln { color: #4b5263; text-align: right; padding-right: 16px; user-select: none; }
""" + FORMATTER.get_style_defs(".code")


def capture_html(code, title, first_line):
    """Construit la page HTML d'une capture (numéros de ligne + couleurs)."""
    highlighted = highlight(code, PythonLexer(), FORMATTER).rstrip("\n").split("\n")
    start = first_line or 1
    rows = []
    for i, line in enumerate(highlighted):
        number = str(start + i) if first_line else ""
        rows.append(f'<span class="ln">{number}</span><span class="code">{line or " "}</span>')
    return f"""<html><head><meta charset="utf-8"><style>{CAPTURE_CSS}</style></head><body>
<div class="window"><div class="bar">
<span class="dot" style="background:#ff5f56"></span><span class="dot" style="background:#ffbd2e"></span>
<span class="dot" style="background:#27c93f"></span><span class="title">{html.escape(title)}</span></div>
<pre>{''.join(rows)}</pre></div></body></html>"""


# -------------------------------------------------------------
# 3. La liste des captures : (identifiant, fichier, extrait)
# -------------------------------------------------------------
def snippets():
    s = {}
    s["config"] = ("src/config.py", *extract_names("src/config.py",
                   {"RANDOM_SEED", "N_TRAIN_PER_CLASS", "N_TEST_PER_CLASS", "NEGATIONS",
                    "VECTORIZER_SETTINGS", "EXPERIMENTS"}))
    s["load_reviews"] = ("src/data_loader.py", *extract_def("src/data_loader.py", "load_reviews"))
    s["load_data"] = ("src/data_loader.py", *extract_def("src/data_loader.py", "load_data"))
    s["check_quality"] = ("src/data_validation.py", *extract_def("src/data_validation.py", "check_quality"))
    s["clean_text"] = ("src/preprocessing.py", *extract_def("src/preprocessing.py", "clean_text"))
    s["fix_negation"] = ("src/preprocessing.py", *extract_def("src/preprocessing.py", "fix_negation"))
    s["analyze_review"] = ("src/spacy_processor.py", *extract_def("src/spacy_processor.py", "analyze_review"))
    s["spacy_lemmas"] = ("src/spacy_processor.py", *extract_def("src/spacy_processor.py", "get_lemmas"))
    s["remove_stopwords"] = ("src/spacy_processor.py", *extract_def("src/spacy_processor.py", "remove_stopwords"))
    s["process_many"] = ("src/spacy_processor.py", *extract_def("src/spacy_processor.py", "process_many"))
    s["to_wordnet_pos"] = ("src/nltk_processor.py", *extract_def("src/nltk_processor.py", "to_wordnet_pos"))
    s["get_stems"] = ("src/nltk_processor.py", *extract_def("src/nltk_processor.py", "get_stems"))
    s["nltk_lemmas"] = ("src/nltk_processor.py", *extract_def("src/nltk_processor.py", "get_lemmas"))
    s["spacy_columns"] = ("src/spacy_processor.py", *extract_def("src/spacy_processor.py", "spacy_columns"))
    s["build_dataset"] = ("src/feature_engineering.py", *extract_def("src/feature_engineering.py", "build_dataset"))
    s["excel_chars"] = ("src/data_validation.py", *extract_def("src/data_validation.py", "remove_excel_illegal_characters"))
    s["train_model"] = ("src/model_training.py", *extract_def("src/model_training.py", "train_model"))
    s["evaluate"] = ("src/model_evaluation.py", *extract_def("src/model_evaluation.py", "evaluate"))
    s["prepare_text"] = ("src/feature_engineering.py", *extract_def("src/feature_engineering.py", "prepare_text"))
    s["predict_review"] = ("src/model_training.py", *extract_def("src/model_training.py", "predict_review"))
    s["mcnemar"] = ("notebooks/05_sentiment_classification.ipynb",
                    *extract_notebook_cell("notebooks/05_sentiment_classification.ipynb", "binomtest"))
    s["explain_review"] = ("src/model_training.py", *extract_def("src/model_training.py", "explain_review"))
    s["app_analyzer"] = ("app/streamlit_app.py", *extract_between("app/streamlit_app.py",
                         'elif page == "Analyseur de sentiment"', '    # ---- Le même avis'))
    s["app_compare"] = ("app/streamlit_app.py", *extract_between("app/streamlit_app.py",
                        '    # ---- Le même avis', 'elif page == "Explorateur NLP"'))
    s["test_leak"] = ("tests/test_models.py",
                      *extract_def("tests/test_models.py", "test_train_model_fits_vocabulary_on_train_only"))
    s["test_negations"] = ("tests/test_preprocessing.py",
                           *extract_def("tests/test_preprocessing.py", "test_stopword_filter_keeps_negations"))
    return s


def make_captures(page):
    """Crée un PNG par extrait et renvoie {identifiant: chemin de l'image}."""
    images = {}
    for key, (file, code, first_line) in snippets().items():
        page.set_content(capture_html(shorten(code), file, first_line))
        path = CODE_IMG / f"{key}.png"
        page.locator("body").screenshot(path=str(path))
        images[key] = path
        print("capture :", path.name)
    return images


# -------------------------------------------------------------
# 4. Le guide HTML puis le PDF
# -------------------------------------------------------------
def build_pdf():
    template = (ROOT / "scripts" / "guide_template.html").read_text(encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        page = browser.new_page(device_scale_factor=2)
        images = make_captures(page)

        # On remplace {{code:xxx}} par l'image de la capture xxx
        for key, path in images.items():
            template = template.replace("{{code:" + key + "}}",
                                        f'<img class="code" src="{path.as_uri()}">')
        # {{img:chemin}} -> une image du projet (figures, captures de l'appli)
        while "{{img:" in template:
            start = template.index("{{img:")
            end = template.index("}}", start)
            relative = template[start + 6:end]
            template = template[:start] + (ROOT / relative).as_uri() + template[end + 2:]

        html_path = DOCS / "guide.html"
        html_path.write_text(template, encoding="utf-8")
        page = browser.new_page()
        page.goto(html_path.as_uri())
        page.wait_for_load_state("networkidle")
        pdf_path = DOCS / "Guide_Projet_Sentiment_NLP.pdf"
        page.pdf(path=str(pdf_path), format="A4", print_background=True,
                 margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
        browser.close()
        html_path.unlink()          # le HTML intermédiaire ne sert plus
        print("PDF :", pdf_path)


if __name__ == "__main__":
    build_pdf()
