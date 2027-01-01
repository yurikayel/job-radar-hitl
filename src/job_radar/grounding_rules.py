"""Shared regex patterns, vocabularies, and normalization helpers for grounding audits."""

from __future__ import annotations

import re
import unicodedata

METRIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:,\d{3})+(?:\.\d+)?(?:[kKmMbB]\+?|%|x)?\+?"
    r"|(?<![A-Za-z0-9])\d+(?:[.,]\d+)?(?:[kKmMbB]\+?|%|x)?\+?(?=$|\s|[.,;:)/])"
)
CONTEXT_INT_RE = re.compile(
    r"\b(\d+(?:,\d{3})*)\+?(?:\s+[A-Za-z-]+){0,2}\s+(?:engineers?|developers?|devs?|squads?|teams?|microservices?|services?|"
    r"pipelines?|screens?|endpoints?|users?|clients?|customers?|merchants?|downloads?|servers?|nodes?|"
    r"incidents?|prs?|pull\s+requests?|years?|yrs?|anos?|months?|weeks?|days?|ms|milliseconds?|seconds?|"
    r"minutes?|dollars?|usd|percent|million|billion|thousand|apps?|wallets?|partners?)\b",
    re.IGNORECASE,
)
SPELLED_METRIC_RE = re.compile(
    r"\b(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|"
    r"ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"two|three|four|five|six|seven|eight|nine)(?:[-\s]+(?:one|two|three|four|five|six|seven|eight|nine))?)"
    r"(?:\s+[A-Za-z-]+){0,2}\s+(?:engineers?|developers?|squads?|teams?|microservices?|services?|pipelines?|screens?|"
    r"users?|clients?|merchants?|downloads?|million|billion|thousand|percent|fold|years?)\b"
    r"|\b(?:doubled|tripled|quadrupled|halved|threefold|twofold|fourfold|tenfold)\b",
    re.IGNORECASE,
)

_PT_UNIT = (
    r"dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|onze|doze|treze|"
    r"catorze|quatorze|quinze|dezesseis|dezessete|dezoito|dezenove"
)
_PT_TEN = r"vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa"
_PT_HUNDRED = r"cem|cento|duzent[oa]s|trezent[oa]s|quatrocent[oa]s|quinhent[oa]s"
_PT_NUM = (
    rf"(?:(?:{_PT_HUNDRED})(?:\s+e\s+(?:(?:{_PT_TEN})(?:\s+e\s+(?:um|uma|{_PT_UNIT}))?|{_PT_UNIT}|um|uma))?"
    rf"|(?:{_PT_TEN})(?:\s+e\s+(?:um|uma|{_PT_UNIT}))?|{_PT_UNIT})"
)
_PT_NOUN = (
    r"engenheir[oa]s?|desenvolvedor(?:es|as)?|devs?|squads?|times?|equipes?|"
    r"micros?servic[oa]s?|servic[oa]s?|pipelines?|telas?|endpoints?|usuari[oa]s?|"
    r"clientes?|lojistas?|downloads?|servidores?|incidentes?|anos?|meses?|"
    r"semanas?|dias?|mil|milh(?:ao|oes)|bilh(?:ao|oes)|vezes|por\s+cento"
)
_PT_MULT = (
    r"dobrou|dobramos|triplicou|triplicamos|quadruplicou|quadruplicamos|"
    r"(?:reduziu|reduzimos|cortou|cortamos)\s+pela\s+metade|pela\s+metade"
)
PT_SPELLED_METRIC_RE = re.compile(
    rf"\b(?:{_PT_NUM})\s+(?:de\s+)?(?:{_PT_NOUN})\b"
    rf"|\b(?:um|uma)\s+(?:milh(?:ao|oes)|bilh(?:ao|oes))\b"
    rf"|\b(?:{_PT_MULT})\b",
    re.IGNORECASE,
)

FOUNDER_SCOPE_RE = re.compile(
    r"\b(?:founded|co-?founded|invented|owned\s+end-to-end|owned\s+the\s+entire|"
    r"solely\s+built|built\s+from\s+scratch|designed\s+from\s+scratch|single-handedly|"
    r"fundou|fundei|cofundou|cofundei|inventou|criou\s+do\s+zero|construiu\s+do\s+zero|"
    r"projetou\s+do\s+zero|liderou\s+de\s+ponta\s+a\s+ponta|dono\s+de\s+ponta\s+a\s+ponta|"
    r"responsavel\s+integral|sozinh[oa])\b",
    re.IGNORECASE,
)
ARCHITECT_SCOPE_RE = re.compile(
    r"\b(?:architected|spearheaded|pioneered|directed|led\s+the\s+entire|"
    r"arquitetou|arquitetei|liderou\s+tod[oa]|liderou\s+integralmente|pioneir[oa])\b",
    re.IGNORECASE,
)
LOW_SCOPE_SOURCE_RE = re.compile(
    r"\b(?:contributed\s+to|assisted|supported|helped|maintained|participated|collaborated|"
    r"shadowed|paired\s+on|reviewed|fixed\s+bugs|patched|"
    r"contribuiu|contribui|auxiliou|auxiliei|apoiou|apoiei|ajudou|ajudei|"
    r"manteve|mantive|participou|participei|colaborou|colaborei|atuou\s+em|atuei\s+em)\b",
    re.IGNORECASE,
)
ELEVATED_ROLE_RE = re.compile(
    r"\b(?:cto|ceo|coo|cpo|cio|vp|svp|evp|vice[- ]president|vice[- ]presidente|"
    r"director|diretor(?:a)?|head\s+of|principal|staff|distinguished|fellow|"
    r"chief\s+architect|arquiteto\s+chefe|engineering\s+manager|"
    r"gerente\s+de\s+engenharia|tech\s+lead|lider\s+tecnico|lead\s+engineer)\b",
    re.IGNORECASE,
)
SENIOR_ROLE_RE = re.compile(
    r"\b(?:senior|sr\.?)\s+(?:android|mobile|software|kotlin|java|ios|flutter|backend|frontend|"
    r"engineer|developer|dev|engenheir[oa]|desenvolvedor(?:a)?)\b"
    r"|\b(?:engenheir[oa]|desenvolvedor(?:a)?)(?:\s+(?:android|mobile|de\s+software))?\s+senior\b",
    re.IGNORECASE,
)
DECADE_EXPERIENCE_RE = re.compile(
    r"\b(?:over\s+a\s+decade|more\s+than\s+a\s+decade|a\s+decade\s+of|"
    r"decades\s+of|mais\s+de\s+uma\s+decada|uma\s+decada\s+de|decadas\s+de)\b",
    re.IGNORECASE,
)
YEARS_COUNT_RE = re.compile(r"\b(\d+)\+?\s*(?:years?|yrs?|anos?)\b", re.IGNORECASE)

AT_COMPANY_RE = re.compile(r"\b(?:at|for|with|na|no)\s+([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*)?)\b")
HTML_ENTRY_RE = re.compile(
    r'<div\s+class="entry"[^>]*data-company="([^"]+)"[^>]*>(.*?)</div>\s*(?=<div\s+class="entry"|</section>|$)',
    re.IGNORECASE | re.DOTALL,
)
KNOWN_TECH_SKILLS = (
    "Kubernetes",
    "Terraform",
    "GraphQL",
    "Apollo",
    "PyTorch",
    "TensorFlow",
    "Rust",
    "Golang",
    "Kafka",
    "AWS",
    "GCP",
    "Azure",
    "React Native",
    "React",
    "Angular",
    "TypeScript",
    "Python",
    "Docker",
    "Redis",
    "MongoDB",
    "Elasticsearch",
    "Spark",
    "Airflow",
    "Snowflake",
    "dbt",
    "RxJava",
    "Dagger",
    "Koin",
    "SQLDelight",
    "Datadog",
    "Crashlytics",
    "Appium",
    "Firebase",
    "Compose Multiplatform",
)
COMPANY_STOPWORDS = frozenset(
    {
        "Android",
        "Kotlin",
        "Java",
        "Swift",
        "Flutter",
        "Jetpack",
        "Compose",
        "Room",
        "Clean",
        "Architecture",
        "GitHub",
        "Jenkins",
        "Actions",
        "Keystore",
        "Certificate",
        "Pinning",
        "Summary",
        "Experience",
        "Skills",
        "Education",
        "Languages",
        "Remote",
        "Senior",
        "Mobile",
        "English",
        "Spanish",
        "Portuguese",
        "Brazil",
        "Latin",
        "America",
        "United",
        "States",
        "The",
        "This",
        "That",
        "Production",
        "Selected",
        "Work",
        "Quality",
        "Delivery",
        "Security",
        "Google Play",
        "App Store",
        "CI",
        "CD",
        "REST",
        "SQL",
        "SQLite",
        "JSON",
        "API",
        "SDK",
    }
)
DEFAULT_ALLOWED_SMALL = {"1", "2", "3", "4", "5"}


_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0410": "A",
        "\u0412": "B",
        "\u0415": "E",
        "\u041a": "K",
        "\u041c": "M",
        "\u041d": "H",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0422": "T",
        "\u0425": "X",
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0391": "A",
        "\u0392": "B",
        "\u0395": "E",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a7": "X",
    }
)


BIDI_CONTROL_RE = re.compile(r"[\u202a-\u202e\u2066-\u2069\u200e\u200f\u061c]")


def has_bidi_controls(text: str) -> bool:
    """Return True if text contains Unicode bidirectional override, isolate, or mark controls."""
    return BIDI_CONTROL_RE.search(text) is not None


def strip_invisible_controls(text: str) -> str:
    """Remove Unicode format (Cf) characters including zero-width and bidi controls."""
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def normalize_for_audit(text: str) -> str:
    """Fold NFKC compatibility forms, strip invisible Cf chars, and map common homoglyphs."""
    folded = unicodedata.normalize("NFKC", text)
    visible = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return visible.translate(_HOMOGLYPH_MAP)


def is_metrics_todo_id(source_id: str) -> bool:
    """Return True for metrics_todo:* IDs including case, whitespace, accent, NFKC, and Cf variants."""
    folded = strip_accents(normalize_for_audit(source_id)).lower()
    return re.sub(r"\s+", "", folded).startswith("metrics_todo:")


def strip_accents(text: str) -> str:
    """Fold Unicode accents so PT-BR accented and ASCII forms match identically."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_phrase(text: str) -> str:
    """Normalize whitespace, case, and accents for spelled-out phrase matching."""
    return re.sub(r"\s+", " ", strip_accents(text).lower().strip())
