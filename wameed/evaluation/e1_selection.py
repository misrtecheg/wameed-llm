"""Independent validation reconciliation, quality screening and deterministic sampling."""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from urllib.parse import unquote, urlsplit

from .e1_common import E1ValidationError, normalize_repository, sha256_bytes

SHARED_WORD_RUN_THRESHOLD = 13
TARGET_VALIDATION_DOCUMENTS = 24
MIN_PASSAGE_WORDS = 120
SAMPLING_PREFIX = "E1-v1|"
ALLOWED_WIKI_SOURCE = "ar.wikipedia.org"
ALLOWED_WIKI_LICENCE = "CC BY-SA 4.0"
MARKUP_RE = re.compile(r"\{\{|\}\}|\[\[|\]\]|<ref|==|https?://|__")
LIST_RESIDUE_RE = re.compile(r"[•◄►●◆▸‡■□]")
DIGIT_RUN_RE = re.compile(r"\d{5,}")
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")


def canonical_source_id(url: str) -> str:
    """Canonical URL identity used for exclusion joins and deterministic ordering."""
    if not isinstance(url, str) or not url.strip():
        return ""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = unquote(parts.path or "")
    path = path.replace("_", " ")
    path = re.sub(r"\s+", " ", path).strip("/")
    if not scheme or not netloc:
        return ""
    return f"{scheme}://{netloc}/{path}"


def normalize_title_for_identity(title: str) -> str:
    if not isinstance(title, str):
        return ""
    return normalize_repository(title.replace("_", " "))


def _passage_arabic_ratio(text: str) -> float:
    arabic = len(ARABIC_RE.findall(text))
    latin = len(LATIN_RE.findall(text))
    return arabic / (arabic + latin) if (arabic + latin) else 0.0


def split_article_paragraphs(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n\s*\n", text) if part and part.strip()]


def is_prose_paragraph(paragraph: str) -> bool:
    """Conservative prose test used to find the first natural prose paragraph."""
    text = paragraph.strip()
    if not text:
        return False
    if text.startswith(("=", "{|", "|}", "|", "*", "#", ";", ":", "•", "◄", "►", "●", "◆", "■", "□")):
        return False
    words = text.split()
    if len(words) < 5 or len(text) < 40:
        return False
    if not any(ch in text for ch in ".؟!"):
        return False
    return True


def extract_contiguous_passage(article_text: str, *, min_words: int = MIN_PASSAGE_WORDS):
    """Return (passage_text or None, details) using the fixed paragraph rule."""
    paragraphs = split_article_paragraphs(article_text)
    start = None
    for index, paragraph in enumerate(paragraphs):
        if is_prose_paragraph(paragraph):
            start = index
            break
    if start is None:
        return None, {"reason": "no_prose_paragraph", "paragraph_count": len(paragraphs)}
    buffer: list[str] = []
    count = 0
    for index in range(start, len(paragraphs)):
        paragraph = paragraphs[index]
        buffer.append(paragraph)
        count += len(paragraph.split())
        if count >= min_words:
            passage = "\n\n".join(buffer)
            return passage, {
                "paragraph_start_index": start,
                "paragraph_end_index": index,
                "paragraphs_in_passage": len(buffer),
                "word_count": count,
                "paragraph_count": len(paragraphs),
            }
    return None, {
        "reason": "document_too_short",
        "word_count": count,
        "paragraph_count": len(paragraphs),
    }


def check_passage_quality(passage: str) -> dict:
    """Documented source-text quality gates for selected validation passages."""
    words = passage.split()
    word_count = len(words)
    if word_count < MIN_PASSAGE_WORDS:
        return {"ok": False, "reason": "passage_below_120_words", "word_count": word_count}
    if any((ord(ch) < 32 and ch not in "\n\r\t") or ord(ch) == 127 for ch in passage):
        return {"ok": False, "reason": "control_character"}
    if MARKUP_RE.search(passage):
        return {"ok": False, "reason": "wiki_markup_or_url"}
    if LIST_RESIDUE_RE.search(passage):
        return {"ok": False, "reason": "list_residue"}
    arabic_ratio = _passage_arabic_ratio(passage)
    if arabic_ratio < 0.80:
        return {"ok": False, "reason": "low_arabic_ratio", "arabic_ratio": arabic_ratio}
    digit_fraction = sum(ch.isdigit() for ch in passage) / max(1, len(passage))
    if digit_fraction > 0.10 or DIGIT_RUN_RE.search(passage):
        return {"ok": False, "reason": "excessive_digits", "digit_fraction": digit_fraction}
    unique_ratio = len(set(words)) / max(1, word_count)
    if unique_ratio < 0.30:
        return {"ok": False, "reason": "repetitive_passage", "unique_ratio": unique_ratio}
    return {
        "ok": True,
        "word_count": word_count,
        "char_count": len(passage),
        "arabic_ratio": arabic_ratio,
        "digit_fraction": digit_fraction,
        "unique_word_ratio": unique_ratio,
    }


class OverlapIndex:
    """Exact and 13-word-shingle overlap index over original and normalized text."""

    def __init__(self, threshold: int = SHARED_WORD_RUN_THRESHOLD):
        if threshold < 1:
            raise E1ValidationError("overlap threshold must be positive")
        self.threshold = threshold
        self._base = 1000003
        self._mask = (1 << 64) - 1
        self._pow = pow(self._base, threshold - 1, 1 << 64)
        self._token_ids: dict[str, int] = {}
        self.original_exact: dict[str, str] = {}
        self.normalized_exact: dict[str, str] = {}
        self.original_shingles: dict[str, set[int]] = defaultdict(set)
        self.normalized_shingles: dict[str, set[int]] = defaultdict(set)
        self.unit_counts: Counter = Counter()
        self.shingle_counts: Counter = Counter()

    def _token_id(self, token: str) -> int:
        token_id = self._token_ids.get(token)
        if token_id is None:
            token_id = len(self._token_ids) + 1
            self._token_ids[token] = token_id
        return token_id

    def _shingle_ids(self, tokens: list[str]) -> set[int]:
        n = self.threshold
        if len(tokens) < n:
            return set()
        ids = [self._token_id(t) for t in tokens]
        h = 0
        for value in ids[:n]:
            h = (h * self._base + value) & self._mask
        result = {h}
        for index in range(n, len(ids)):
            h = ((h - ids[index - n] * self._pow) & self._mask)
            h = (h * self._base + ids[index]) & self._mask
            result.add(h)
        return result

    def add_unit(self, label: str, source_id: str, text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            return
        original = text.strip()
        normalized = normalize_repository(text)
        if original:
            self.original_exact.setdefault(original, label)
        if normalized:
            self.normalized_exact.setdefault(normalized, label)
        orig_tokens = original.split()
        norm_tokens = normalized.split()
        orig_shingles = self._shingle_ids(orig_tokens)
        norm_shingles = self._shingle_ids(norm_tokens)
        if orig_shingles:
            self.original_shingles[label].update(orig_shingles)
        if norm_shingles:
            self.normalized_shingles[label].update(norm_shingles)
        self.unit_counts[label] += 1
        self.shingle_counts[label] += max(len(orig_shingles), len(norm_shingles))

    def add_units(self, label: str, units) -> None:
        for source_id, text in units:
            self.add_unit(label, source_id, text)

    def check_text(self, text: str) -> dict:
        original = text.strip() if isinstance(text, str) else ""
        normalized = normalize_repository(text) if isinstance(text, str) else ""
        reasons = []
        matched_labels = {}
        if original in self.original_exact:
            label = self.original_exact[original]
            reasons.append(f"original_exact_duplicate:{label}")
            matched_labels[label] = matched_labels.get(label, 0) + 1
        if normalized in self.normalized_exact:
            label = self.normalized_exact[normalized]
            reasons.append(f"normalized_exact_duplicate:{label}")
            matched_labels[label] = matched_labels.get(label, 0) + 1
        orig_shingles = self._shingle_ids(original.split())
        norm_shingles = self._shingle_ids(normalized.split())
        for label, shingles in self.original_shingles.items():
            hits = orig_shingles & shingles
            if hits:
                reasons.append(f"original_shared_run_or_containment_ge{self.threshold}:{label}")
                matched_labels[label] = matched_labels.get(label, 0) + len(hits)
        for label, shingles in self.normalized_shingles.items():
            hits = norm_shingles & shingles
            if hits:
                reasons.append(f"normalized_shared_run_or_containment_ge{self.threshold}:{label}")
                matched_labels[label] = matched_labels.get(label, 0) + len(hits)
        return {
            "overlap": bool(reasons),
            "reasons": sorted(set(reasons)),
            "matched_labels": dict(sorted(matched_labels.items())),
        }


def _diagnostic_text_units(records: list[dict]):
    units = []
    for row in records:
        case_id = row.get("id")
        if not isinstance(case_id, str):
            case_id = str(row.get("id"))
        for key, value in row.items():
            if isinstance(value, str) and value.strip():
                units.append((f"{case_id}:{key}", value))
    return units


def diagnostic_text_units(records: list[dict]):
    """Public wrapper used by the freeze workflow for training-overlap screening."""
    return _diagnostic_text_units(records)


def reconcile_validation_sources(
    wiki_articles: list[dict],
    pretrain_rows: list[dict],
    pretrain_provenance: list[dict],
    sft_rows: list[dict],
    sft_provenance: list[dict],
    historical_rows: list[dict],
    historical_provenance: list[dict],
) -> dict:
    """Reconcile provenance with source identities and return used article exclusions."""
    if len(pretrain_rows) != len(pretrain_provenance):
        raise E1ValidationError("pretrain rows and provenance rows are not aligned in length")
    if len(sft_rows) != len(sft_provenance):
        raise E1ValidationError("SFT rows and provenance rows are not aligned in length")
    if len(historical_rows) != len(historical_provenance):
        raise E1ValidationError("historical rows and provenance rows are not aligned in length")

    by_url = {}
    by_canonical = {}
    canonical_collisions = Counter()
    title_collisions = Counter()
    pageid_collisions = Counter()
    titles = {}
    pageids = {}
    for index, article in enumerate(wiki_articles):
        if not isinstance(article, dict):
            raise E1ValidationError(f"wiki article row {index} is not an object")
        url = article.get("url")
        pageid = article.get("pageid")
        title = article.get("title")
        cid = canonical_source_id(url) if isinstance(url, str) else ""
        if isinstance(url, str) and url:
            if url in by_url and by_url[url] != index:
                raise E1ValidationError(f"duplicate exact wiki URL identity at row {index}")
            by_url[url] = index
        if cid:
            if cid in by_canonical and by_canonical[cid] != index:
                canonical_collisions[cid] += 1
            else:
                by_canonical[cid] = index
        if isinstance(pageid, int) and not isinstance(pageid, bool):
            if pageid in pageids and pageids[pageid] != index:
                pageid_collisions[str(pageid)] += 1
            else:
                pageids[pageid] = index
        if isinstance(title, str) and title:
            norm_title = normalize_title_for_identity(title)
            if norm_title in titles and titles[norm_title] != index:
                title_collisions[norm_title] += 1
            else:
                titles[norm_title] = index

    used_rows = set()
    unresolved = []

    def mark_used(index: int, origin: str):
        used_rows.add(index)

    # Pretrain provenance: aligned row-by-row; wiki refs resolve to the article pool.
    pretrain_wiki = 0
    pretrain_slice = 0
    for index, (row, prov) in enumerate(zip(pretrain_rows, pretrain_provenance)):
        if not isinstance(row, dict) or set(row) != {"text"} or not isinstance(row.get("text"), str):
            raise E1ValidationError(f"pretrain row {index} is malformed")
        if not isinstance(prov, dict):
            raise E1ValidationError(f"pretrain provenance row {index} is malformed")
        kind = prov.get("kind")
        if kind == "wiki":
            pretrain_wiki += 1
            ref = prov.get("ref") or prov.get("url")
            cid = canonical_source_id(ref) if isinstance(ref, str) else ""
            article_index = by_url.get(ref) if ref in by_url else by_canonical.get(cid)
            if article_index is None:
                unresolved.append({"origin": "pretrain_provenance", "row": index, "reason": "url_unresolved"})
                continue
            article = wiki_articles[article_index]
            prov_title = prov.get("title")
            if isinstance(prov_title, str) and prov_title and prov_title != article.get("title"):
                if normalize_title_for_identity(prov_title) != normalize_title_for_identity(article.get("title", "")):
                    unresolved.append({"origin": "pretrain_provenance", "row": index, "reason": "title_mismatch"})
                    continue
            mark_used(article_index, "pretrain_provenance")
        elif kind == "slice":
            pretrain_slice += 1
            if not isinstance(prov.get("ref"), str) or not prov.get("ref"):
                unresolved.append({"origin": "pretrain_provenance", "row": index, "reason": "missing_slice_ref"})
        else:
            unresolved.append({"origin": "pretrain_provenance", "row": index, "reason": "unknown_kind"})

    # SFT and historical provenance: wiki_ar rows join by row/url/title to the same pool.
    def resolve_wiki_provenance(rows, provenance, origin: str):
        resolved = 0
        for index, prov in enumerate(provenance):
            if not isinstance(prov, dict):
                raise E1ValidationError(f"{origin} provenance row {index} is malformed")
            if prov.get("src") == "wiki_ar":
                row_index = prov.get("row")
                if not isinstance(row_index, int) or isinstance(row_index, bool) or not (0 <= row_index < len(wiki_articles)):
                    unresolved.append({"origin": origin, "row": index, "reason": "source_row_unresolved"})
                    continue
                article = wiki_articles[row_index]
                if prov.get("url") is not None and prov.get("url") != article.get("url"):
                    unresolved.append({"origin": origin, "row": index, "reason": "url_row_mismatch"})
                    continue
                if prov.get("title") is not None and normalize_title_for_identity(prov.get("title")) != normalize_title_for_identity(article.get("title", "")):
                    unresolved.append({"origin": origin, "row": index, "reason": "title_row_mismatch"})
                    continue
                mark_used(row_index, origin)
                resolved += 1
            elif isinstance(prov.get("url"), str) and prov.get("url"):
                cid = canonical_source_id(prov["url"])
                article_index = by_url.get(prov["url"])
                if article_index is None:
                    article_index = by_canonical.get(cid)
                if article_index is None:
                    # Non-wiki_ar authored rows may carry no article identity; only treat
                    # wiki-looking rows as unresolved source identities.
                    if prov.get("src") in ("wiki_en", "gut_en"):
                        continue
                    unresolved.append({"origin": origin, "row": index, "reason": "url_unresolved"})
                    continue
                mark_used(article_index, origin)
                resolved += 1
        return resolved

    sft_wiki_resolved = resolve_wiki_provenance(sft_rows, sft_provenance, "sft_provenance")
    hist_wiki_resolved = resolve_wiki_provenance(historical_rows, historical_provenance, "historical_provenance")

    if unresolved:
        preview = unresolved[:3]
        raise E1ValidationError(
            f"unresolved source identities in training/diagnostic provenance: {len(unresolved)} "
            f"(examples: {preview})"
        )

    excluded_identity = {
        "row_indices": sorted(used_rows),
        "urls": {wiki_articles[i].get("url") for i in used_rows},
        "canonical_urls": {canonical_source_id(wiki_articles[i].get("url", "")) for i in used_rows},
        "pageids": {wiki_articles[i].get("pageid") for i in used_rows},
        "normalized_titles": {
            normalize_title_for_identity(wiki_articles[i].get("title", "")) for i in used_rows
        },
    }
    return {
        "excluded_identity": excluded_identity,
        "excluded_row_count": len(used_rows),
        "pretrain_wiki_rows": pretrain_wiki,
        "pretrain_slice_rows": pretrain_slice,
        "sft_wiki_resolved_rows": sft_wiki_resolved,
        "historical_wiki_resolved_rows": hist_wiki_resolved,
        "identity_collisions": {
            "canonical_url": len(canonical_collisions),
            "normalized_title": len(title_collisions),
            "pageid": len(pageid_collisions),
        },
        "unresolved": unresolved,
    }


def build_validation_overlap_index(
    pretrain_rows: list[dict],
    pretrain_provenance: list[dict],
    sft_rows: list[dict],
    historical_rows: list[dict],
    historical_provenance: list[dict],
    diagnostic_records: list[dict],
    training_index: OverlapIndex | None = None,
) -> OverlapIndex:
    index = training_index or OverlapIndex()
    if len(index.unit_counts) == 0:
        for i, row in enumerate(pretrain_rows):
            prov = pretrain_provenance[i] if i < len(pretrain_provenance) else {}
            source_id = prov.get("ref") or prov.get("url") or f"pretrain_row_{i}"
            index.add_unit("pretrain", source_id, row.get("text", ""))
        for i, row in enumerate(sft_rows):
            index.add_unit("sft_instruction", f"sft_{i}", row.get("instruction", ""))
            index.add_unit("sft_response", f"sft_{i}", row.get("response", ""))
    for i, row in enumerate(historical_rows):
        index.add_unit("historical_instruction", f"hist_{i}", row.get("instruction", ""))
        index.add_unit("historical_response", f"hist_{i}", row.get("response", ""))
    for source_id, text in _diagnostic_text_units(diagnostic_records):
        index.add_unit("supplied_diagnostic", source_id, text)
    return index


def screen_diagnostic_overlap(units: dict[str, list[tuple[str, str]]], training_index: OverlapIndex) -> dict:
    report = {}
    for label, texts in units.items():
        hits = []
        for source_id, text in texts:
            check = training_index.check_text(text)
            if check["overlap"]:
                hits.append({"id": source_id, "reasons": check["reasons"]})
        report[label] = {"checked": len(texts), "overlap_count": len(hits), "hits": hits}
    return report


def sampling_sort_key(source_id: str) -> str:
    return sha256_bytes((SAMPLING_PREFIX + source_id).encode("utf-8"))


def select_validation_documents(
    wiki_articles: list[dict],
    excluded_identity: dict,
    overlap_index: OverlapIndex,
    *,
    target_count: int = TARGET_VALIDATION_DOCUMENTS,
) -> dict:
    """Apply the precommitted sampling rule and quality/overlap rejection rules."""
    excluded_rows = set(excluded_identity.get("row_indices", []))
    excluded_urls = set(excluded_identity.get("urls", []))
    excluded_canonical = set(excluded_identity.get("canonical_urls", []))
    excluded_pageids = set(excluded_identity.get("pageids", []))
    excluded_titles = set(excluded_identity.get("normalized_titles", []))

    identity_rejections = Counter()
    exclusion_log = []
    duplicate_identity_candidates = set()

    canonical_seen = defaultdict(list)
    title_seen = defaultdict(list)
    pageid_seen = defaultdict(list)
    for index, article in enumerate(wiki_articles):
        if not isinstance(article, dict):
            continue
        cid = canonical_source_id(article.get("url", "")) if isinstance(article.get("url"), str) else ""
        if cid:
            canonical_seen[cid].append(index)
        nt = normalize_title_for_identity(article.get("title", ""))
        if nt:
            title_seen[nt].append(index)
        pid = article.get("pageid")
        if isinstance(pid, int) and not isinstance(pid, bool):
            pageid_seen[pid].append(index)
    for groups in (canonical_seen, title_seen, pageid_seen):
        for ids in groups.values():
            if len(ids) > 1:
                duplicate_identity_candidates.update(ids)

    eligible = []
    for index, article in enumerate(wiki_articles):
        if not isinstance(article, dict):
            identity_rejections["invalid_article_row"] += 1
            exclusion_log.append({"row": index, "reason": "invalid_article_row"})
            continue
        url = article.get("url")
        title = article.get("title")
        pageid = article.get("pageid")
        cid = canonical_source_id(url) if isinstance(url, str) else ""
        base_log = {"row": index, "source_id": cid or None, "url": url, "title": title, "pageid": pageid}
        if index in excluded_rows:
            identity_rejections["used_row"] += 1
            exclusion_log.append({**base_log, "reason": "used_row"})
            continue
        if not (isinstance(url, str) and url and cid and isinstance(title, str) and title and isinstance(pageid, int) and not isinstance(pageid, bool)):
            identity_rejections["invalid_identity_fields"] += 1
            exclusion_log.append({**base_log, "reason": "invalid_identity_fields"})
            continue
        if article.get("source") != ALLOWED_WIKI_SOURCE:
            identity_rejections["unsupported_source"] += 1
            exclusion_log.append({**base_log, "reason": "unsupported_source"})
            continue
        if article.get("licence") != ALLOWED_WIKI_LICENCE:
            identity_rejections["unsupported_licence"] += 1
            exclusion_log.append({**base_log, "reason": "unsupported_licence"})
            continue
        if cid in excluded_canonical or url in excluded_urls:
            identity_rejections["used_url"] += 1
            exclusion_log.append({**base_log, "reason": "used_url"})
            continue
        if pageid in excluded_pageids:
            identity_rejections["used_pageid"] += 1
            exclusion_log.append({**base_log, "reason": "used_pageid"})
            continue
        if normalize_title_for_identity(title) in excluded_titles:
            identity_rejections["used_title"] += 1
            exclusion_log.append({**base_log, "reason": "used_title"})
            continue
        if index in duplicate_identity_candidates:
            identity_rejections["duplicate_identity_in_source"] += 1
            exclusion_log.append({**base_log, "reason": "duplicate_identity_in_source"})
            continue
        eligible.append((sampling_sort_key(cid), cid, index, article))

    eligible.sort(key=lambda item: (item[0], item[1]))

    selected = []
    rejection_log = []
    rejection_counts = Counter()
    quality_rejection_counts = Counter()
    overlap_rejection_counts = Counter()

    for order_key, cid, index, article in eligible:
        if len(selected) >= target_count:
            break
        text = article.get("text")
        if not isinstance(text, str) or not text.strip():
            rejection_counts["invalid_text"] += 1
            rejection_log.append({"row": index, "source_id": cid, "reason": "invalid_text"})
            continue
        passage, details = extract_contiguous_passage(text)
        if passage is None:
            reason = details.get("reason", "passage_unavailable")
            rejection_counts[reason] += 1
            rejection_log.append({"row": index, "source_id": cid, "reason": reason, "details": details})
            continue
        quality = check_passage_quality(passage)
        if not quality["ok"]:
            reason = quality["reason"]
            rejection_counts[reason] += 1
            quality_rejection_counts[reason] += 1
            rejection_log.append({"row": index, "source_id": cid, "reason": reason, "details": quality})
            continue
        overlap = overlap_index.check_text(passage)
        if overlap["overlap"]:
            reasons = overlap["reasons"]
            rejection_counts["overlap_rejected"] += 1
            for reason in reasons:
                overlap_rejection_counts[reason.split(":")[0]] += 1
            rejection_log.append(
                {"row": index, "source_id": cid, "reason": "overlap_rejected", "overlap_reasons": reasons}
            )
            continue
        record = {
            "document_index": index,
            "canonical_source_id": cid,
            "url": article.get("url"),
            "pageid": article.get("pageid"),
            "title": article.get("title"),
            "source": article.get("source"),
            "licence": article.get("licence"),
            "topic": article.get("topic"),
            "category": article.get("category"),
            "sampling_order_key": order_key,
            "passage_text": passage,
            "passage_words": len(passage.split()),
            "passage_chars": len(passage),
            "paragraph_details": details,
            "quality": quality,
        }
        selected.append(record)
        overlap_index.add_unit("selected_validation", cid, passage)
        rejection_counts["selected"] += 1

    return {
        "sampling_rule": {
            "prefix": SAMPLING_PREFIX,
            "hash": "SHA-256 of UTF-8 prefix + canonical source ID",
            "sort": "ascending hex digest, tie-break canonical source ID",
            "target": target_count,
            "one_passage_per_article": True,
            "passage_rule": (
                "start at first nonempty prose paragraph; accumulate complete paragraphs in order "
                "until first boundary at or above 120 whitespace-separated words"
            ),
        },
        "thresholds": {
            "shared_word_run": SHARED_WORD_RUN_THRESHOLD,
            "min_passage_words": MIN_PASSAGE_WORDS,
            "arabic_ratio_min": 0.80,
            "max_digit_fraction": 0.10,
            "min_unique_word_ratio": 0.30,
        },
        "compared_fields": [
            "original_text_exact",
            "normalized_text_exact",
            "original_whitespace_word_13gram_shingles",
            "normalized_word_13gram_shingles",
        ],
        "limits_of_detection": [
            "Exact original and repository-normalized full-text equality",
            "Shared runs of 13 original whitespace words or 13 repository-normalized words",
            "Passage containment of 13 or more words is included in the shingle intersection",
            "Does not detect paraphrases, reordered words, shorter shared sequences, or cross-script semantic similarity",
        ],
        "eligible_count": len(eligible),
        "identity_rejections": dict(sorted(identity_rejections.items())),
        "exclusion_log": exclusion_log,
        "excluded_used_rows": len(excluded_rows),
        "excluded_used_identities": {
            "urls": len(excluded_urls),
            "canonical_urls": len(excluded_canonical),
            "pageids": len(excluded_pageids),
            "normalized_titles": len(excluded_titles),
        },
        "target_count": target_count,
        "selected_count": len(selected),
        "coverage": len(selected) / target_count if target_count else None,
        "validation_status": "available" if selected else "blocked",
        "selected": selected,
        "rejection_counts": dict(sorted(rejection_counts.items())),
        "quality_rejection_counts": dict(sorted(quality_rejection_counts.items())),
        "overlap_rejection_counts": dict(sorted(overlap_rejection_counts.items())),
        "rejection_log": rejection_log,
    }
