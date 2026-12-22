#!/usr/bin/env python3
"""Build metadata-only accepted-paper presets from public and local indexes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
from html import unescape
import ipaddress
import itertools
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata
from urllib.parse import parse_qs, urlencode, unquote, urlsplit

import requests

from p_accept.fetchers.datasets import _resolve_primary_openalex_source


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/presets"
PAPERLISTS = "https://raw.githubusercontent.com/papercopilot/paperlists/main"
OPENALEX = "https://api.openalex.org"
DAC_PROGRAM = "https://confcats-siteplex.s3.amazonaws.com/dac/images/dac-2026_program_july-22.pdf"
HEADERS = {"User-Agent": "P-Accept/1.0 (conference metadata catalog)"}
PAPER_VENUES = {
    "iclr": ("ICLR", "Machine Learning", (2025, 2026)),
    "nips": ("NeurIPS", "Machine Learning", (2024, 2025)),
    "icml": ("ICML", "Machine Learning", (2024, 2025, 2026)),
    "colm": ("COLM", "Machine Learning", (2024, 2025)),
    "aaai": ("AAAI", "Artificial Intelligence", (2025,)),
    "cvpr": ("CVPR", "Computer Vision", (2024, 2025)),
    "iccv": ("ICCV", "Computer Vision", (2025,)),
    "eccv": ("ECCV", "Computer Vision", (2024,)),
    "acl": ("ACL", "Natural Language Processing", (2024, 2025)),
    "emnlp": ("EMNLP", "Natural Language Processing", (2024,)),
    "kdd": ("KDD", "Data Mining", (2024,)),
}
ARCH_VENUES = ("ISCA", "ASPLOS", "MICRO", "HPCA", "DAC")
OPEN_VENUES = {"OSDI": "Systems", "SOSP": "Systems", "SIGMOD": "Databases",
               "CHI": "HCI", "CCS": "Security"}
TIERS = {
    "oral": "oral", "spotlight": "spotlight", "highlight": "spotlight",
    "poster": "poster", "accept": "main", "accepted": "main", "main": "main",
    "award": "award", "award candidate": "main",
}
MAIN_TRACKS = {"", "main", "main track", "research", "research track"}
NON_PAPER = re.compile(
    r"^(?:front matter|table of contents|proceedings of|copyright page|"
    r"author index|(?:program|organizing) committee|welcome message|"
    r"(?:message|welcome) from the|session overview|"
    r"(?:keynote|panel|tutorial|workshop|poster abstract|invited talk)(?:\s*[:—–-]|$))",
    re.I,
)
PRIVATE_TEXT = re.compile(
    r"\b(?:https?://|ftp://|file:/|www\.)\S*|"
    r"(?<!\w)(?:~[/\\]|[a-z]:\\|/(?:home|tmp|mnt|Users|var|etc|media|opt)/)\S*|"
    r"\b(?:split_papers|publisher_copies|draft-proceedings)[/\\]\S*|"
    r"\b[\w.+%{}-]+\s*@\s*[\w.-]+\.[a-z]{2,}\b|"
    r"\b[\w.-]+\.(?:com|org|net|edu|io|ai|dev|gov|pdf)(?:[/?#]\S*)?(?![\w.])",
    re.I,
)
ARXIV = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})(?:v\d+)?", re.I)
TOKEN_ID = re.compile(r"[A-Za-z0-9_.:-]+")
FORUM = re.compile(r"[A-Za-z0-9_-]{6,40}")
DOI = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", re.I)
PDF_HOSTS = {
    "arxiv.org", "openreview.net", "openaccess.thecvf.com", "aclanthology.org",
    "proceedings.mlr.press", "www.usenix.org", "usenix.org", "proceedings.neurips.cc",
    "papers.nips.cc", "papers.neurips.cc", "www.ecva.net", "ecva.net", "ojs.aaai.org",
}
# Match technical terms only so OCR headers, affiliations and names cannot
# become keywords. Keep the matching vocabulary independent of each paper.
ARCH_TERMS = """
accelerator|address translation|arithmetic|ASIC|bandwidth|branch prediction|
cache|cache coherence|chiplet|circuit|cloud computing|compiler|compression|
computer architecture|computer vision|concurrency|convolution|critical path|
cryptography|CXL|data movement|dataflow|deep learning|design automation|DRAM|
dynamic voltage scaling|edge computing|embedded systems|energy efficiency|
error correction|fault tolerance|feature extraction|federated learning|flash memory|
floating point|formal verification|FPGA|garbage collection|GNN|GPU|graph neural network|
hardware|hardware prefetching|HBM|high-level synthesis|hybrid bonding|in-memory computing|
instruction cache|instruction scheduling|instruction set|interconnect|inference|KV cache|
large language model|latency|LLM|logic synthesis|machine learning|memory|memory controller|
memory hierarchy|microarchitecture|mixed precision|multicore|neural network|
near-memory processing|network-on-chip|non-volatile memory|operating system|optimization|
parallel processing|physical design|pipeline|placement|power management|prefetching|
processing-in-memory|processor|quantization|quantum computing|ray tracing|reliability|
reinforcement learning|RISC-V|routing|RTL|scheduling|security|signal processing|simulation|
sparse attention|sparse matrix|sparsity|speculation|SRAM|storage|tensor|thermal management|
throughput|timing closure|transformer|vectorization|virtual memory|virtualization|VLSI|wafer|
abstraction|access pattern|active learning|adversarial attack|allocation|analog|approximation|
array|assembly|attention|authentication|automation|batching|binary|bitstream|buffer|
calibration|capacitor|capacitive coupling|characterization|checkpointing|clock|clock gating|
clustering|code generation|codecs|coding|configuration|contention|control flow|controller|
co-optimization|computational graph|consistency|constraint|context switch|core|correction|
correlation|coverage|crossbar|cryptographic|datacenter|debugging|decoding|decomposition|
deduplication|denoising|dependency|detection|digital|distributed computing|distributed systems|
divergence|DMA|DVFS|dynamic programming|ECC|embedding|emulation|encoding|encryption|ensemble|
execution|fabrication|fault injection|feature map|feedback|fine-tuning|firmware|flip-flop|
floorplanning|formal methods|fragmentation|frequency|gate|gate sizing|GEMM|generative AI|
gradient|graph|graph partitioning|hardware security|hashing|heterogeneous computing|
homomorphic encryption|IC|indexing|instruction|integer|integrated circuit|integration|interface|
interrupt|iteration|kernel|leakage|linear algebra|locality|logic|low-power|machine translation|
mapping|matrix|matrix multiplication|memory bandwidth|memory traffic|metadata|microcontroller|
migration|mitigation|multimodal|multiplication|multiprocessor|mutation|netlist|noise|nonlinearity|
normalization|offloading|on-chip|operating temperature|operator|packet|parallelism|parameter|
partitioning|placement optimization|polynomial|portability|power delivery|power gating|
prediction|precision|profiling|protocol|pruning|query|queue|race condition|reconfiguration|
reconstruction|reduction|redundancy|register|register allocation|regression|rendering|replication|
reservation|retrieval|robustness|rollback|runtime|sampling|scalability|scheduler|search space|
serialization|side channel|signal|silicon|SIMD|SIMT|solver|spatial|standard cell|static analysis|
static timing analysis|stochastic|superconducting|supervised learning|switch|synthesis|
system call|temperature|temporal|thermal|thread|tiling|timing|toolchain|topology|
transaction|transistor|tuning|validation|variability|verification|voltage|vulnerability|
warp|wear leveling|wirelength|workload|zero-knowledge proof
""".replace("\n", "").split("|")
ARCH_PATTERN = re.compile(
    r"(?<![\w-])(?:" + "|".join(map(re.escape, sorted(ARCH_TERMS, key=len, reverse=True)))
    + r")(?:s|es)?(?![\w-])", re.I,
)


def get_json(url, *, params=None):
    """Read public metadata, retrying transient HTTP and transport errors."""
    for attempt in range(3):
        try:
            response = requests.get(url, headers=HEADERS, params=params, timeout=(15, 120))
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as error:
            if attempt == 2 or error.response.status_code < 500:
                raise
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise


def clean_text(value):
    if not isinstance(value, str):
        return ""
    return " ".join(unicodedata.normalize("NFC", unescape(value)).split())


def title_of(value):
    title = clean_text(value)
    if title.startswith('"') and title.endswith('"') and title.count('"') == 2:
        title = title[1:-1].strip()
    if not title or len(title) > 400 or PRIVATE_TEXT.search(title) or NON_PAPER.search(title):
        return ""
    return title


def tags_of(values):
    if isinstance(values, str):
        values = re.split(r"[,;\n]", values)
    selected = {}
    for value in values or []:
        tag = PRIVATE_TEXT.sub("", clean_text(value)).strip(" ,;.-")
        if tag and len(tag) <= 85 and len(tag.split()) <= 12 and not re.search(r"[@/\\]{2}|@", tag):
            selected.setdefault(tag.casefold(), tag)
    result = []
    for tag in list(selected.values())[:10]:
        if len(", ".join([*result, tag])) > 220:
            break
        result.append(tag)
    return ", ".join(result)


def arxiv_of(value):
    value = clean_text(value)
    value = re.sub(r"^https?://(?:www\.)?arxiv\.org/(?:abs|pdf)/|^arxiv:", "", value, flags=re.I)
    value = value.split("?", 1)[0].split("#", 1)[0].removesuffix(".pdf")
    return re.sub(r"v\d+$", "", value) if ARXIV.fullmatch(value) else ""


def forum_of(row, urls):
    for key in ("openreview_forum", "openreview_id"):
        value = clean_text(row.get(key))
        if FORUM.fullmatch(value):
            return value
    for value in urls:
        parts = urlsplit(value)
        if parts.hostname == "openreview.net" and parts.path in ("/forum", "/pdf"):
            forum = parse_qs(parts.query).get("id", [""])[0]
            if FORUM.fullmatch(forum):
                return forum
    return ""


def direct_pdf(value, *, oa=False):
    parts = urlsplit(value)
    host = parts.hostname
    if parts.scheme not in {"http", "https"} or not host or parts.username or parts.password:
        return ""
    if "." not in host or host.endswith((".local", ".localhost", ".internal", ".test")):
        return ""
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        return ""
    if not oa and host not in PDF_HOSTS:
        return ""
    if re.search(r"\s|@|\\", unquote(parts.path)):
        return ""
    if host == "openreview.net" and parts.path == "/pdf":
        forum = parse_qs(parts.query).get("id", [""])[0]
        return f"https://openreview.net/pdf?id={forum}" if FORUM.fullmatch(forum) else ""
    if host == "ojs.aaai.org" and re.fullmatch(r"/index.php/AAAI/article/(?:view|download)/\d+/\d+", parts.path):
        return parts._replace(scheme="https", query="", fragment="").geturl()
    if parts.path.lower().endswith(".pdf") or (oa and not parts.query):
        return parts._replace(scheme="https", query="", fragment="").geturl()
    return ""


def metadata(prefix, row, title, tier, *, area="", keywords="", urls=(), oa_urls=()):
    urls = [clean_text(url) for url in urls if url]
    forum = forum_of(row, urls)
    arxiv = next(filter(None, map(arxiv_of, (row.get("arxiv_id"), row.get("id"), *urls))), "")
    pdf = next(filter(None, (direct_pdf(url, oa=True) for url in oa_urls)), "")
    if not pdf:
        pdf = next(filter(None, map(direct_pdf, urls)), "")
    if not pdf and arxiv:
        pdf = f"https://arxiv.org/pdf/{arxiv}"
    if not pdf and forum:
        pdf = f"https://openreview.net/pdf?id={forum}"
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", clean_text(row.get("doi")), flags=re.I)
    source_id = clean_text(row.get("id"))
    if not TOKEN_ID.fullmatch(source_id) or len(source_id) > 90 or PRIVATE_TEXT.search(source_id):
        source_id = hashlib.sha256(title.casefold().encode()).hexdigest()[:20]
    area = clean_text(area)
    item = {
        "id": f"{prefix}_{source_id}", "title": title, "tier": tier,
        "area": area if len(area) <= 100 and not PRIVATE_TEXT.search(area) else "",
        "keywords": keywords, "pdf_url": pdf, "arxiv_id": arxiv,
        "openreview_id": forum, "doi": doi if DOI.fullmatch(doi) else "",
    }
    return {field: value for field, value in item.items() if value}


def paper_tier(row, directory):
    track = clean_text(row.get("track")).casefold()
    if track not in MAIN_TRACKS:
        return ""
    decision = clean_text(row.get("decision")).casefold()
    status = clean_text(row.get("status")).casefold() or decision
    if re.search(r"reject|withdraw|workshop|findings|demo", decision):
        return ""
    match = re.fullmatch(r"accept(?:ed)?\s*[:(-]\s*(oral|spotlight|poster|main)\s*\)?", status)
    if match:
        return match[1]
    if directory == "aaai" and status == "technical" and track == "main":
        return "main"
    if directory == "acl" and status in {"long", "short"} and re.fullmatch(
        r"\d{4}\.acl-(?:long|short)\.\d+", clean_text(row.get("id"))
    ):
        return "main"
    # KDD's published schedule uses a blank status for accepted research talks.
    if directory == "kdd" and not status and track == "main" and clean_text(row.get("session")):
        return "main"
    if directory in {"cvpr", "iccv"} and not status and re.fullmatch(
        rf"https://openaccess\.thecvf\.com/content/{directory.upper()}\d{{4}}/papers/[^/]+\.pdf",
        clean_text(row.get("pdf")),
    ):
        return "main"
    return TIERS.get(status, "")


def paper_copilot(directory, year, cache):
    venue, domain, _ = PAPER_VENUES[directory]
    slug = venue.lower()
    url = f"{PAPERLISTS}/{directory}/{directory}{year}.json"
    local = ROOT / f"data/raw/iclr{year}_paperlist.json"
    cached = cache / f"{directory}{year}.json" if cache else None
    if directory == "iclr" and local.is_file():
        rows = json.loads(local.read_bytes())
    elif cached and cached.is_file():
        rows = json.loads(cached.read_bytes())
    else:
        try:
            rows = get_json(url)
        except requests.HTTPError as error:
            if error.response.status_code == 404 and (directory, year) in {("nips", 2025), ("icml", 2026)}:
                print(f"Skip {venue} {year} (upstream year unavailable)")
                return None
            raise
    papers = []
    for row in rows:
        tier = paper_tier(row, directory)
        title = title_of(row.get("title"))
        if not tier or not title:
            continue
        proceeding = clean_text(row.get("proceeding"))
        mlr = re.fullmatch(r"https://proceedings\.mlr\.press/(v\d+)/(\w+)\.html", proceeding)
        urls = [row.get(key) for key in ("pdf", "openreview", "arxiv", "oa", "site", "proceeding")]
        if mlr:
            urls.insert(0, f"https://proceedings.mlr.press/{mlr[1]}/{mlr[2]}/{mlr[2]}.pdf")
        papers.append(metadata(f"{venue.upper()}{year}", row, title, tier,
                               area=row.get("primary_area"), keywords=tags_of(row.get("keywords")), urls=urls))
    count = len({title_key(paper["title"]) for paper in papers})
    if count < 50:
        print(f"Skip {venue} {year} ({count} qualifying titles, minimum 50)")
        return None
    return venue, slug, year, domain, url, papers


def title_key(title):
    return "".join(c for c in unicodedata.normalize("NFKC", title).casefold() if c.isalnum())


def iclr_2027(raw=None):
    """Build the accepted-paper catalog from the four pinned public metadata files."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    raw = raw or ROOT / "data/raw/iclr_pool"
    sources = json.loads((ROOT / "data/iclr_2027_sources.json").read_bytes())
    for name, source in sources.items():
        digest = hashlib.sha256()
        with (raw / name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != source["sha256"]:
            raise ValueError(f"ICLR source has changed: {name}")

    cols = ["id", "number", "status", "title", "primary_area"]
    submissions = pq.read_table(raw / "submissions.parquet", columns=cols).to_pylist()
    active = {r["id"]: r["number"] for r in submissions if r["status"] == "Submission"}
    decisions = {}
    cols = ["kind", "invitation", "signature", "forum_id", "submission_number", "content"]
    for batch in pq.ParquetFile(raw / "notes.parquet").iter_batches(2048, columns=cols):
        for note in batch.filter(pc.equal(batch.column("kind"), "decision")).to_pylist():
            key = note["forum_id"]
            if (note["signature"] != "Program_Chairs" or note["invitation"] != "Decision"
                    or key in decisions or active.get(key) != note["submission_number"]):
                raise ValueError(f"Invalid or duplicate ICLR decision for {key}")
            decisions[key] = json.loads(note["content"])["decision"]
    if decisions.keys() != active.keys() or Counter(decisions.values()) != {
        "Accept": 10876, "Reject": 22056, "Conditional Accept": 19,
    }:
        raise ValueError("Unexpected ICLR 2027 decision coverage")

    accepted = {key: [] for key, label in decisions.items() if label == "Accept"}
    for review in pq.read_table(raw / "reviews.parquet", columns=["forum_id", "rating"]).to_pylist():
        if review["forum_id"] in accepted:
            accepted[review["forum_id"]].append(review["rating"])
    with (raw / "papers_2027.jsonl").open(encoding="utf-8") as f:
        tags = {m["id"]: tags_of(m["keywords"]) for m in map(json.loads, f) if m["id"] in accepted}
    papers = []
    for row in submissions:
        key = row["id"]
        if key not in accepted:
            continue
        scores = accepted[key]
        # Presentation assignments and award decisions are still unknown.
        proxy = len(scores) >= 2 and all(score == 4 for score in scores)
        paper = metadata(
            "ICLR2027", {"id": key, "openreview_id": key}, title_of(row["title"]),
            "provisional_top" if proxy else "main", area=row["primary_area"], keywords=tags[key],
        )
        if proxy:
            paper.update(proxy_basis="unanimous_4_of_4", review_count=len(scores))
        papers.append(paper)
    if (len(papers) != 10876 or len({title_key(p.get("title", "")) for p in papers} - {""}) != len(papers)
            or {p["openreview_id"] for p in papers} != set(accepted)
            or Counter(p["review_count"] for p in papers if "review_count" in p) != {3: 38, 2: 1}):
        raise ValueError("Unexpected December ICLR 2027 coverage or provisional cohort")
    source = sources["notes.parquet"]["url"].replace("/resolve/", "/tree/").split("/data/")[0]
    return "ICLR", "iclr", 2027, "Machine Learning", source, papers


def first_page_metadata(path, indexed_title):
    """Read first-page title lines and text for transient topic extraction."""
    import pymupdf

    prefix = title_key(indexed_title)[:20]
    try:
        with pymupdf.open(path) as document:
            page = document[0]
            blocks = page.get_text("dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
    except (OSError, RuntimeError, ValueError, IndexError):
        return "", ""
    lines = []
    for block in blocks:
        for line in block.get("lines", []):
            spans = line["spans"]
            content = "".join(span["text"] for span in spans).strip()
            if content:
                size = max(span["size"] for span in spans if span["text"])
                lines.append((content, size, line["bbox"]))
    page_text = "\n".join(line[0] for line in lines)
    for i, (content, size, box) in enumerate(lines[:24]):
        key = title_key(content)
        if size < 12 or len(key) < 8 or not (prefix.startswith(key) or key.startswith(prefix)):
            continue
        for continuation, next_size, next_box in lines[i+1:i+5]:
            if abs(next_size - size) > 0.6 or not -1 < next_box[1] - box[1] < size * 1.8:
                break
            content += " " + continuation
            box = next_box
        if len(title_key(content)) >= min(20, len(title_key(indexed_title))):
            return content, page_text
    return "", page_text


def dac_research_sessions():
    import pymupdf

    response = requests.get(DAC_PROGRAM, headers=HEADERS, timeout=(15, 90))
    response.raise_for_status()
    with pymupdf.open(stream=response.content, filetype="pdf") as program:
        text = "\n".join(page.get_text() for page in program)
    sections = re.split(r"Session Type:[ \t]*([^\n]+)\n", text)
    sessions = [title_key(sections[i+1]) for i in range(1, len(sections), 2)
                if sections[i].strip() == "Research Manuscript"]
    if not sessions:
        raise ValueError("DAC 2026 program contains no recognizable research manuscript sessions")
    return " ".join(sessions)


def architecture(library):
    index = library / "_index"
    enrich_file = index / "_ai_enrich.json"
    enrich = json.loads(enrich_file.read_bytes()) if enrich_file.is_file() else {}
    awards = json.loads((ROOT / "data/architecture_best_papers.json").read_bytes())["venues"]
    for venue in ARCH_VENUES:
        for year in (2025, 2026):
            key = f"{venue}_{year}"
            path = index / f"{key}.json"
            if not path.is_file():
                print(f"Skip {venue} {year} (local index unavailable)")
                continue
            award_ids = {row["id"] for row in awards.get(key, {}).get("award_papers", [])}
            program = dac_research_sessions() if key == "DAC_2026" else None
            papers = []
            for row in json.loads(path.read_bytes())["papers"]:
                paper_id = row["id"]
                track = clean_text(row.get("track")).casefold()
                if track not in MAIN_TRACKS:
                    continue
                source_title = clean_text(row.get("title"))
                if program is not None and (not source_title or title_key(source_title) not in program):
                    continue
                abstract = enrich.get(paper_id, {}).get("abstract") or ""
                noisy_title = year == 2025 and venue in {"ISCA", "MICRO", "DAC"}
                if noisy_title or len(abstract) < 330:
                    recovered, page_text = first_page_metadata(library / row["path"], source_title)
                    if noisy_title:
                        source_title = recovered
                    if len(abstract) < 330 and re.search(r"\babstract\b", page_text, flags=re.I):
                        abstract = page_text
                title = title_of(source_title)
                if not title:
                    continue
                if isinstance(abstract, str):
                    parts = re.split(r"\babstract\b\s*[:—–.-]*\s*", abstract, maxsplit=1, flags=re.I)
                    abstract = re.split(r"\b(?:index terms|keywords|introduction|references)\b",
                                        parts[-1], maxsplit=1, flags=re.I)[0][:4000]
                else:
                    abstract = ""
                terms = ARCH_PATTERN.findall(PRIVATE_TEXT.sub("", f"{title} {abstract}"))
                ranked = Counter(term.lower() for term in terms)
                keywords = tags_of([term for term, _ in ranked.most_common(10)])
                row = dict(row, id=paper_id.rsplit("-", 1)[-1])
                papers.append(metadata(f"{venue}{year}", row, title,
                                       "award" if paper_id in award_ids else "main",
                                       keywords=keywords, urls=(row.get("pdf_url"), row.get("arxiv"))))
            if papers:
                domain = "Hardware and EDA" if venue == "DAC" else "Computer Architecture"
                source = "AI-library proceedings index"
                if program is not None:
                    source += f"; {DAC_PROGRAM}"
                yield venue, venue.lower(), year, domain, source, papers


def openalex_source(venue):
    if venue == "OSDI":
        # The resolver's full name includes USENIX, but OpenAlex indexes the
        # source under this name. It currently has gaps in recent years.
        return _resolve_primary_openalex_source("Operating Systems Design and Implementation", headers=HEADERS)
    return _resolve_primary_openalex_source(venue, headers=HEADERS)


def openalex_works(source, year, *, extra_filters=""):
    params = {
        "filter": f"primary_location.source.id:{source},publication_year:{year}{extra_filters}",
        "per-page": 200,
        "select": "id,title,doi,type,primary_location,locations,best_oa_location,keywords,concepts",
    }
    if os.environ.get("OPENALEX_API_KEY"):
        params["api_key"] = os.environ["OPENALEX_API_KEY"]
    # OpenAlex refuses cursor paging past page 1 without an API key. Page
    # paging needs no key and reaches 10,000 results.
    for page in itertools.count(1):
        response = get_json(f"{OPENALEX}/works", params=dict(params, page=page))
        works = response["results"]
        yield from works
        if len(works) < 200:
            break


def openalex_paper(venue, year, source, work):
    location = work.get("primary_location") or {}
    primary_source = location.get("source") or {}
    if primary_source.get("id") != f"https://openalex.org/{source}":
        return None
    if work.get("type") not in {"article", "conference-paper", "proceedings-article"}:
        return None
    # ACM indexes companion and main proceedings under some of the same
    # source IDs. Reject ancillary titles and restrict book IDs where known.
    title = title_of(work.get("title"))
    if not title:
        return None
    doi = work.get("doi") or ""
    book = {
        "CHI": {2025: "3706598", 2024: "3613904"},
        "CCS": {2025: "3719027", 2024: "3658644"},
        "SOSP": {2025: "3731569", 2024: "3694715"},
    }.get(venue, {}).get(year)
    if book and not doi.startswith(f"https://doi.org/10.1145/{book}."):
        return None
    labels = [tag.get("display_name", "") for tag in (work.get("keywords") or work.get("concepts") or [])]
    oa_locations = [work.get("best_oa_location"), *work.get("locations", [])]
    oa_urls = [loc["pdf_url"] for loc in oa_locations if loc and loc.get("is_oa") and loc.get("pdf_url")]
    row = dict(work, id=work["id"].rsplit("/", 1)[-1])
    urls = [loc.get("landing_page_url") for loc in oa_locations if loc and loc.get("is_oa")]
    return metadata(f"{venue}{year}", row, title, "main", keywords=tags_of(labels),
                    urls=urls, oa_urls=oa_urls)


def usenix_osdi():
    """Use the official proceedings when OpenAlex lacks the recent OSDI volumes."""
    year = 2025
    base = "https://www.usenix.org"
    prefix = "/conference/osdi25/presentation/"
    schedule_url = f"{base}/conference/osdi25/technical-sessions"
    response = requests.get(schedule_url, headers=HEADERS, timeout=40)
    response.raise_for_status()
    articles = re.findall(r'<article\b[^>]*class="[^"]*\bnode-paper\b[^"]*"[^>]*>(.*?)</article>',
                          response.text, flags=re.S)
    links = {}
    for article in articles:
        heading = re.search(r'<h2>\s*<a href="(' + prefix + r'[^"]+)">(.+?)</a>', article, flags=re.S)
        if heading and 'class="usenix-schedule-media pdf"' in article:
            title = title_of(re.sub(r"<[^>]+>", "", heading[2]))
            if title:
                links[heading[1]] = title, "award" if "Awarded Best Paper!" in article else "main"

    def presentation(item):
        path, (title, tier) = item
        response = requests.get(f"{base}{path}", headers=HEADERS, timeout=30)
        response.raise_for_status()
        pdf = re.search(r'href="((?:https://www\.usenix\.org)?/system/files/osdi25[^"]*\.pdf)"',
                        response.text, flags=re.I)
        if not pdf:
            return None
        url = f"{base}{pdf[1]}" if pdf[1].startswith("/") else pdf[1]
        keywords = tags_of(ARCH_PATTERN.findall(title))
        return metadata("OSDI2025", {"id": path.rsplit("/", 1)[-1]}, title, tier,
                        keywords=keywords, urls=(url,))

    with ThreadPoolExecutor(max_workers=8) as pool:
        papers = list(filter(None, pool.map(presentation, links.items())))
    if len(papers) < 25:
        raise ValueError(f"USENIX OSDI 2025 returned only {len(papers)} proceedings papers")
    return "OSDI", "osdi", year, "Systems", schedule_url, papers


def openalex(venue, domain):
    if venue == "SIGMOD":
        return sigmod_research()
    _, source = openalex_source(venue)
    if source:
        for year in (2025, 2024):
            papers = []
            for work in openalex_works(source, year):
                paper = openalex_paper(venue, year, source, work)
                if paper:
                    papers.append(paper)
            if len({paper["title"].casefold() for paper in papers}) >= 25:
                query = urlencode({"filter": f"primary_location.source.id:{source},publication_year:{year}"})
                return venue, venue.lower(), year, domain, f"{OPENALEX}/works?{query}", papers
    if venue == "OSDI":
        return usenix_osdi()
    print(f"Skip {venue} (no OpenAlex primary-source year with at least 25 papers)")
    return None


def sigmod_research():
    # Since 2023 ACM publishes SIGMOD research papers in PACMMOD. The
    # conference source itself primarily contains the companion proceedings.
    source = "S4387289859"
    accepted_url = "https://2025.sigmod.org/sigmod_papers.shtml"
    response = requests.get(accepted_url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    research = response.text.split('<h3 id="round4">', 1)[-1]
    titles = re.findall(r"<li>\s*<b>(.*?)</b>", research, flags=re.S | re.I)
    accepted = {title_key(clean_text(re.sub(r"<[^>]+>", "", t))) for t in titles}
    papers = []
    filters = ",biblio.volume:2|3,biblio.issue:1|3|6"
    for work in openalex_works(source, "2024|2025", extra_filters=filters):
        if title_key(work.get("title") or "") in accepted:
            paper = openalex_paper("SIGMOD", 2025, source, work)
            if paper:
                papers.append(paper)
    if len(papers) < 25:
        raise ValueError(f"SIGMOD 2025 has only {len(papers)} matching PACMMOD research papers")
    return "SIGMOD", "sigmod", 2025, "Databases", (
        f"https://openalex.org/{source}; {accepted_url}"
    ), papers


def compact_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def write_catalog(presets):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_conferences": 0,
        "total_papers": 0,
        "presets": [],
    }
    with TemporaryDirectory(dir=OUTPUT.parent) as temporary:
        stage = Path(temporary)
        for venue, slug, year, domain, source, papers in sorted(presets, key=lambda p: (p[1], p[2])):
            key = f"{slug}_{year}"
            filename = f"{key}.json.gz"
            # Prefer the strongest presentation label when a title is listed twice.
            tier_order = ("award", "oral", "spotlight", "provisional_top", "poster", "main")
            by_title = {}
            for paper in sorted(papers, key=lambda p: (tier_order.index(p["tier"]), -len(p), p["id"])):
                by_title.setdefault(title_key(paper["title"]), paper)
            by_id = {paper["id"]: paper for paper in by_title.values()}
            papers = sorted(by_id.values(), key=lambda p: p["id"])
            payload = gzip.compress(compact_json(papers), compresslevel=9, mtime=0)
            (stage / filename).write_bytes(payload)
            manifest["presets"].append({
                "key": key, "venue": venue, "slug": slug, "year": year, "domain": domain,
                "count": len(papers), "direct_pdf_count": sum("pdf_url" in p for p in papers),
                "tiers": dict(sorted(Counter(p["tier"] for p in papers).items())),
                "source": source, "filename": filename, "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            })
            if any(p["tier"] == "provisional_top" for p in papers):
                manifest["presets"][-1]["provisional_top"] = {
                    "as_of": "2026-12-20", "official": False,
                    "purpose": "Temporary Best Paper / Oral comparison",
                    "rule": "Accepted with at least two reviews, all rated 4/4",
                }
        if not manifest["presets"]:
            raise ValueError("Invalid catalog size: no presets")
        old_manifest = OUTPUT / "manifest.json"
        old = {}
        if old_manifest.exists():
            old = {p["filename"]: p for p in json.loads(old_manifest.read_bytes())["presets"]}
        new_files = {p["filename"] for p in manifest["presets"]}
        for filename in sorted(new_files):
            (stage / filename).replace(OUTPUT / filename)
        # A preset the build has no source for is kept, not unlinked: a partial source list
        # (no MICCAI directory, no OpenAlex) must not delete files it never rebuilt.
        for filename, entry in sorted(old.items()):
            if filename in new_files or not (OUTPUT / filename).exists():
                continue
            if not re.fullmatch(r"[a-z0-9]+_\d{4}\.json\.gz", filename):
                continue
            manifest["presets"].append(entry)
        manifest["presets"].sort(key=lambda p: (p["slug"], p["year"]))
        manifest["total_conferences"] = len(manifest["presets"])
        manifest["total_papers"] = sum(p["count"] for p in manifest["presets"])
        manifest_bytes = compact_json(manifest) + b"\n"
        (stage / "manifest.json").write_bytes(manifest_bytes)
        total_bytes = sum(p["size_bytes"] for p in manifest["presets"]) + len(manifest_bytes)
        if total_bytes > 8_000_000:
            raise ValueError(f"Invalid catalog size: {total_bytes:,} bytes")
        (stage / "manifest.json").replace(old_manifest)

    print(f"{'Preset':<18} {'Papers':>8} {'Direct PDFs':>12} {'Size (MB)':>11}")
    for item in manifest["presets"]:
        print(f"{item['key']:<18} {item['count']:>8,} {item['direct_pdf_count']:>12,} {item['size_bytes']/1e6:>11.3f}")
    direct_count = sum(p["direct_pdf_count"] for p in manifest["presets"])
    print(f"{'Total':<18} {manifest['total_papers']:>8,} {direct_count:>12,} {total_bytes/1e6:>11.3f}")
    print(f"{manifest['total_conferences']} presets. Total size includes manifest.json.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iclr-2027-only", action="store_true",
                        help="Refresh only the pinned December 2026 ICLR 2027 preset offline")
    parser.add_argument("--architecture-library", type=Path, default=Path(os.environ.get(
        "P_ACCEPT_ARCH_LIB", Path.home() / "Desktop/AI-library")))
    parser.add_argument("--paperlist-cache", type=Path, default=os.environ.get("P_ACCEPT_PAPERLIST_CACHE"),
                        help="Optional directory of previously downloaded official PaperCopilot JSON files")
    args = parser.parse_args()
    if args.iclr_2027_only:
        write_catalog([iclr_2027()])
        return
    paperlist_jobs = [(directory, year) for directory, (_, _, years) in PAPER_VENUES.items() for year in years]
    with ThreadPoolExecutor(max_workers=8) as pool:
        public = [pool.submit(paper_copilot, directory, year, args.paperlist_cache)
                  for directory, year in paperlist_jobs]
        public.extend(pool.submit(openalex, venue, domain) for venue, domain in OPEN_VENUES.items())
        presets = list(architecture(args.architecture_library))
        presets.extend(result for job in public if (result := job.result()))
    write_catalog(presets)


if __name__ == "__main__":
    main()
