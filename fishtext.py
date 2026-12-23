#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fishtext.py - semantic search with expanded, deduplicated contexts."""

from __future__ import annotations

import os
import sys
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np


def _chunk(
    path: str,
    start_line: int,
    end_line: int,
    text: str,
    similarity: float = 0.0,
    level: str = "",
) -> dict:
    return {
        "path": path,
        "start_line": start_line,
        "end_line": end_line,
        "text": text,
        "similarity": similarity,
        "level": level,
    }


class Fishtext:
    """Semantic search over text files using model2vec static embeddings."""

    DEFAULT_MODEL = "minishlab/blink-multilingual-64M"
    DEFAULT_LLM_MODEL = "default"

    EXPAND_RATE_PERCENTILE = 95.0
    EXPAND_MAX_LINES = 1300

    ELBOW_RATIO = 0.75
    ELBOW_GAP = 0.08
    ELBOW_MIN_KEEP = 1
    ELBOW_MAX_KEEP = 50
    RELEVANCE_FLOOR = 0.125

    MIN_CHUNK_CHARS = 20
    MAX_FILE_SIZE_MIB = 1.0

    OUTPUT_HEAD_LINES = 5
    OUTPUT_TAIL_LINES = 5
    OUTPUT_MATCH_MAX_LINES = 14
    OUTPUT_MATCH_MAX_CHARS = 1000

    TARGET_HINTS = 10
    MAX_ATTEMPTS = 20
    MIN_HINT_LEN = 5
    LLM_TIMEOUT = 30.0

    SEARCH_PROMPTS = [
        "What exactly does the user want to find? Write ONLY a short relative query in the original language.",

        "Rewrite the request using alternative terminology and synonyms. Output ONLY a short English query.",

        "Identify the specific operations, methods, or mechanisms involved. Write ONLY a few words in the original language.",

        "What underlying subject or technical concept does this request relate to? Output ONLY keywords to find.",

        "Describe the essential properties of the desired result. Write ONLY one short sentence in the original language.",

        "Output ONLY SHORT ONE LINE example of what could satisfy this request.",

        "What can satisfy this request? Write ONLY a SHORT ONE LINE sample.",
    ]

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        llm_url: str = "",
        llm_model: str = DEFAULT_LLM_MODEL,
        max_file_size_mib: float = MAX_FILE_SIZE_MIB,
        include_hidden: bool = False,
        verbose: bool = False,
        query_expand_prompts: list[str] | None = None
    ):
        if max_file_size_mib <= 0:
            raise ValueError("max_file_size_mib must be greater than zero")

        self.model = model
        self.llm_url = llm_url
        self.llm_model = llm_model
        self.max_file_size_mib = max_file_size_mib
        self.include_hidden = include_hidden
        self.verbose = verbose
        self._embedder = None
        self._last_qvec = None
        self._search_prompts = (
            query_expand_prompts if query_expand_prompts is not None else self.SEARCH_PROMPTS
        )

    # ---------- logging ----------

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg, file=sys.stderr, flush=True)

    # ---------- embeddings ----------

    def _load_embedder(self):
        if self._embedder is not None:
            return self._embedder

        try:
            from model2vec import StaticModel
        except ImportError as exc:
            raise SystemExit("pip install model2vec") from exc

        self._embedder = StaticModel.from_pretrained(self.model)
        self._log(f"[embed] model2vec: {self.model}")
        return self._embedder

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._load_embedder()
        vectors = np.asarray(model.encode(texts), dtype=np.float32)

        if vectors.ndim == 1:
            vectors = vectors[None, :]

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    # ---------- LLM query expansion ----------

    def _make_llm_client(self):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("pip install openai") from exc

        url = self.llm_url.strip().rstrip("/")
        if url.endswith("/chat/completions"):
            url = url[:-len("/chat/completions")]
        if not url.endswith("/v1"):
            url += "/v1"

        client = OpenAI(
            base_url=url,
            api_key="dummy",
            timeout=self.LLM_TIMEOUT,
        )

        return client

    def _expand_query(self, task: str) -> list[str]:
        hints = [task]
        seen = {task.lower()}

        if not self.llm_url:
            return hints

        try:
            client = self._make_llm_client()
        except Exception as exc:
            self._log(f"[llm] unavailable: {exc}")
            return hints

        attempts = 0
        prompt_index = 0

        while len(hints) < len(self._search_prompts) and attempts < self.MAX_ATTEMPTS:
            prompt = self._search_prompts[prompt_index % len(self._search_prompts)]
            prompt_index += 1
            attempts += 1

            try:
                response = client.chat.completions.create(
                    model=self.llm_model,
                    messages=[
                        {
                            "role": "user",
                            "content": f"Prompt: `{task}`\n\n{prompt}\n",
                        }
                    ],
                    max_tokens=64,
                    temperature=0.7,
                )
                answer = (response.choices[0].message.content or "").strip()
                self._log(f"{prompt} -> {answer}")
            except Exception as exc:
                self._log(f"[expand] LLM error: {exc}")
                continue

            answer = " ".join(answer.split()).strip()
            if len(answer) < self.MIN_HINT_LEN:
                continue
            if answer.lower() in {
                "none", "n/a", "na", "null", "undefined", "unknown", "nothing"
            }:
                continue

            key = answer.casefold()
            if key in seen:
                continue

            seen.add(key)
            hints.append(answer)
            self._log(f"+")

        return hints

    # ---------- file filtering ----------

    @staticmethod
    def _is_binary(path: Path) -> bool:
        try:
            size = path.stat().st_size
            if size == 0:
                return False

            with path.open("rb") as stream:
                head = stream.read(8192)
                if b"\x00" in head:
                    return True

                if size > 8192:
                    stream.seek(size // 2)
                    if b"\x00" in stream.read(8192):
                        return True

            return False
        except OSError:
            return True

    def _iter_files(self, root: Path, recursive: bool):
        iterator = root.rglob("*") if recursive else root.iterdir()

        for path in sorted(iterator):
            if not path.is_file():
                continue

            try:
                relative = path.relative_to(root)
            except ValueError:
                continue

            if not self.include_hidden and any(
                part.startswith(".") for part in relative.parts
            ):
                continue

            try:
                if path.stat().st_size > self.max_file_size_mib * 1024 * 1024:
                    continue
            except OSError:
                continue

            if self._is_binary(path):
                continue

            yield path

    # ---------- chunking ----------

    @staticmethod
    def _indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" \t"))

    @staticmethod
    def _split_lines(lines: list[str]) -> list[tuple[int, int]]:
        return [
            (index, index + 1)
            for index, line in enumerate(lines)
            if line.strip()
        ]

    @staticmethod
    def _split_paragraphs(lines: list[str]) -> list[tuple[int, int]]:
        ranges = []
        start = 0

        for index, line in enumerate(lines):
            if not line.strip():
                if index > start:
                    ranges.append((start, index))
                start = index + 1

        if start < len(lines):
            ranges.append((start, len(lines)))

        return ranges

    def _split_blocks(self, lines: list[str]) -> list[tuple[int, int]]:
        """Find nested indentation blocks, including complete functions/classes."""
        ranges = []
        line_count = len(lines)

        for index, line in enumerate(lines):
            if not line.strip():
                continue

            indent = self._indent_of(line)
            next_index = index + 1

            while next_index < line_count and not lines[next_index].strip():
                next_index += 1

            if next_index >= line_count:
                continue
            if self._indent_of(lines[next_index]) <= indent:
                continue

            end = next_index + 1
            while end < line_count:
                if (
                    lines[end].strip()
                    and self._indent_of(lines[end]) <= indent
                ):
                    break
                end += 1

            ranges.append((index, end))

        return ranges

    def _split_file(self, path: Path, root: Path) -> list[dict]:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return []

        lines = text.splitlines()
        if not lines:
            return []

        relative_path = str(path.relative_to(root))
        chunks = []
        seen = set()

        def emit(start: int, end: int, level: str) -> None:
            key = (relative_path, start + 1, end)
            if key in seen:
                return

            body = "\n".join(lines[start:end])
            if len(body.strip()) < self.MIN_CHUNK_CHARS:
                return

            seen.add(key)
            chunks.append(
                _chunk(relative_path, start + 1, end, body, 0.0, level)
            )

        for start, end in self._split_lines(lines):
            emit(start, end, "line")
        for start, end in self._split_paragraphs(lines):
            emit(start, end, "paragraph")
        for start, end in self._split_blocks(lines):
            emit(start, end, "block")

        return chunks

    def _make_chunk(
        self,
        relative_path: str,
        start: int,
        end: int,
        lines: list[str],
    ) -> Optional[dict]:
        body = "\n".join(lines[start:end])
        if len(body.strip()) < self.MIN_CHUNK_CHARS:
            return None

        return _chunk(
            relative_path,
            start + 1,
            end,
            body,
            0.0,
            "container",
        )

    # ---------- context expansion and grouping ----------

    def _expand_hits(
        self,
        selected: list[dict],
        root_path: Path,
    ) -> list[dict]:
        """Expand hits, then group identical contexts with their exact matches."""
        if not selected:
            return []

        by_path = defaultdict(list)
        for hit in selected:
            by_path[hit["path"]].append(hit)

        chains = []
        all_rates = []

        for relative_path, group in by_path.items():
            try:
                lines = (root_path / relative_path).read_text(
                    encoding="utf-8",
                    errors="ignore",
                ).splitlines()
            except OSError:
                for original in group:
                    chains.append((original, []))
                continue

            paragraphs = self._split_paragraphs(lines)
            blocks = self._split_blocks(lines)
            cache = {}

            def make_candidate(rng: tuple[int, int], level: str):
                start, end = rng
                key = (start, end, level)

                if key not in cache:
                    if end - start > self.EXPAND_MAX_LINES:
                        cache[key] = None
                    else:
                        candidate = self._make_chunk(
                            relative_path,
                            start,
                            end,
                            lines,
                        )

                        if candidate is None:
                            cache[key] = None
                        else:
                            candidate["level"] = level
                            vector = self.embed([candidate["text"]])[0]
                            candidate["similarity"] = float(
                                vector @ self._last_qvec
                            )
                            cache[key] = candidate

                return cache[key]

            def containing(
                ranges: list[tuple[int, int]],
                start: int,
                end: int,
            ) -> list[tuple[int, int]]:
                return [
                    (left, right)
                    for left, right in ranges
                    if left <= start and right >= end
                ]

            for original in group:
                candidates = []
                start = original["start_line"] - 1
                end = original["end_line"]

                if original["level"] == "line":
                    found = containing(paragraphs, start, end)
                    if found:
                        paragraph_range = found[0]
                        candidate = make_candidate(paragraph_range, "paragraph")
                        if candidate is not None:
                            candidates.append(candidate)
                            start, end = paragraph_range

                for block_range in containing(blocks, start, end):
                    if block_range == (start, end):
                        continue

                    candidate = make_candidate(block_range, "block")
                    if candidate is not None:
                        candidates.append(candidate)

                candidates.sort(
                    key=lambda candidate: (
                        candidate["end_line"] - candidate["start_line"],
                        candidate["start_line"],
                    )
                )

                unique = []
                seen_ranges = set()
                for candidate in candidates:
                    key = (candidate["start_line"], candidate["end_line"])
                    if key not in seen_ranges:
                        seen_ranges.add(key)
                        unique.append(candidate)

                chain = []
                previous = original

                for candidate in unique:
                    if not (
                        candidate["start_line"] <= previous["start_line"]
                        and candidate["end_line"] >= previous["end_line"]
                    ):
                        continue

                    added_chars = len(candidate["text"]) - len(previous["text"])
                    if added_chars <= 0:
                        continue

                    rate = (
                        (previous["similarity"] - candidate["similarity"])
                        * 1000.0 / added_chars
                    )
                    chain.append(candidate)

                    if rate > 0:
                        all_rates.append(rate)

                    previous = candidate

                chains.append((original, chain))

        if all_rates:
            rate_limit = float(
                np.percentile(all_rates, self.EXPAND_RATE_PERCENTILE)
            )
        else:
            rate_limit = float("inf")

        self._log(
            f"[expand] rate limit={rate_limit:.6f} "
            f"(percentile={self.EXPAND_RATE_PERCENTILE}, samples={len(all_rates)})"
        )

        grouped = {}

        for original, candidates in chains:
            current = original

            for candidate in candidates:
                if not (
                    candidate["start_line"] <= current["start_line"]
                    and candidate["end_line"] >= current["end_line"]
                ):
                    continue

                added_chars = len(candidate["text"]) - len(current["text"])
                if added_chars <= 0:
                    continue

                rate = (
                    (current["similarity"] - candidate["similarity"])
                    * 1000.0 / added_chars
                )
                accepted = rate <= rate_limit

                self._log(
                    f"[expand-test] {candidate['start_line']}-"
                    f"{candidate['end_line']} "
                    f"similarity={candidate['similarity']:.4f} "
                    f"rate={rate:.6f} added={added_chars}"
                )
                self._log(
                    f"[expand-rate] {original['path']}:"
                    f"{current['start_line']}-{current['end_line']} -> "
                    f"{candidate['start_line']}-{candidate['end_line']} "
                    f"rate={rate:.6f} added={added_chars} "
                    f"{'accept' if accepted else 'reject'}"
                )

                if accepted:
                    current = candidate

            key = (
                original["path"],
                current["start_line"],
                current["end_line"],
                current["text"],
            )

            if key not in grouped:
                grouped[key] = {
                    "path": original["path"],
                    "start_line": current["start_line"],
                    "end_line": current["end_line"],
                    "text": current["text"],
                    "expanded": current["text"],
                    "similarity": original["similarity"],
                    "expanded_similarity": current["similarity"],
                    "level": current["level"],
                    "matches": [],
                }

            match = {
                "start_line": original["start_line"],
                "end_line": original["end_line"],
                "text": original["text"],
                "similarity": original["similarity"],
                "level": original["level"],
            }
            match_key = (
                match["start_line"],
                match["end_line"],
                match["text"],
                match["level"],
            )

            existing = grouped[key]["matches"]
            if not any(
                (
                    item["start_line"],
                    item["end_line"],
                    item["text"],
                    item["level"],
                ) == match_key
                for item in existing
            ):
                existing.append(match)

            grouped[key]["similarity"] = max(
                grouped[key]["similarity"],
                original["similarity"],
            )

        results = list(grouped.values())
        for result in results:
            result["matches"].sort(
                key=lambda match: (
                    match["start_line"],
                    match["end_line"],
                    -match["similarity"],
                )
            )
            result["match_count"] = len(result["matches"])

        results.sort(
            key=lambda result: (
                -result["similarity"],
                result["path"],
                result["start_line"],
                result["end_line"],
            )
        )
        return results

    # ---------- whole-file consolidation ----------

    def _consolidate_files(
        self,
        results: list[dict],
        root_path: Path,
    ) -> list[dict]:
        """
        Merge multiple results from the same file into one full-file result.

        File extensions are deliberately ignored. Exact original hits remain
        available in the combined result's matches list.
        """
        by_path = defaultdict(list)
        for result in results:
            by_path[result["path"]].append(result)

        consolidated = []

        for relative_path, group in by_path.items():
            # A single result does not need consolidation.
            if len(group) == 1:
                consolidated.append(group[0])
                continue

            try:
                full_text = (root_path / relative_path).read_text(
                    encoding="utf-8",
                    errors="ignore",
                )
            except OSError:
                consolidated.extend(group)
                continue

            lines = full_text.splitlines()
            if not lines:
                consolidated.extend(group)
                continue

            matches = []
            seen_matches = set()

            for result in group:
                for match in result.get("matches", []):
                    key = (
                        match["start_line"],
                        match["end_line"],
                        match["text"],
                        match["level"],
                    )
                    if key not in seen_matches:
                        seen_matches.add(key)
                        matches.append(match)

            matches.sort(
                key=lambda match: (
                    match["start_line"],
                    match["end_line"],
                    -match["similarity"],
                )
            )

            best_similarity = max(
                result["similarity"] for result in group
            )

            try:
                full_vector = self.embed([full_text])[0]
                expanded_similarity = float(full_vector @ self._last_qvec)
            except Exception as exc:
                self._log(f"[consolidate] embedding failed for {relative_path}: {exc}")
                expanded_similarity = max(
                    result["expanded_similarity"] for result in group
                )

            consolidated.append({
                "path": relative_path,
                "start_line": 1,
                "end_line": len(lines),
                "text": full_text,
                "expanded": full_text,
                "similarity": best_similarity,
                "expanded_similarity": expanded_similarity,
                "level": "file",
                "matches": matches,
                "match_count": len(matches),
            })

            self._log(
                f"[consolidate] {relative_path}: "
                f"{len(group)} results -> full file "
                f"({len(lines)} lines, {len(matches)} matches)"
            )

        consolidated.sort(
            key=lambda result: (
                -result["similarity"],
                result["path"],
                result["start_line"],
            )
        )
        return consolidated

    # ---------- adaptive hit selection ----------

    def _elbow_cut(self, similarities: np.ndarray) -> int:
        """Choose the useful prefix of the ranked hits automatically."""
        count = len(similarities)
        if count == 0:
            return 0

        best = float(similarities[0])
        ratio_floor = best * self.ELBOW_RATIO
        keep = min(count, max(self.ELBOW_MIN_KEEP, 1))

        for index in range(1, min(count, self.ELBOW_MAX_KEEP)):
            if similarities[index] < ratio_floor:
                break

            if (
                index >= self.ELBOW_MIN_KEEP
                and similarities[index - 1] - similarities[index] > self.ELBOW_GAP
            ):
                break

            keep = index + 1

        return keep

    # ---------- public API ----------

    def search(
        self,
        query: str,
        root: str = ".",
        recursive: bool = False,
    ) -> list[dict]:
        """Return expanded contexts, consolidated by file when appropriate."""
        hints = self._expand_query(query)
        if not hints:
            return []

        self._log(f"[query] {len(hints)} hints")

        hint_vectors = self.embed(hints)
        query_vector = hint_vectors.mean(axis=0)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm <= 1e-12:
            self._log("[search] query embedding is empty or zero")
            return []

        query_vector = query_vector / query_norm
        self._last_qvec = query_vector

        root_path = Path(root).resolve()
        if not root_path.exists() or not root_path.is_dir():
            raise NotADirectoryError(f"Input directory does not exist: {root_path}")

        all_chunks = []
        for path in self._iter_files(root_path, recursive):
            all_chunks.extend(self._split_file(path, root_path))

        if not all_chunks:
            self._log("[index] no searchable text chunks")
            return []

        counts = defaultdict(int)
        for chunk in all_chunks:
            counts[chunk["level"]] += 1

        self._log(
            f"[index] {len(all_chunks)} chunks "
            f"(line={counts['line']}, paragraph={counts['paragraph']}, "
            f"block={counts['block']})"
        )

        chunk_vectors = self.embed([chunk["text"] for chunk in all_chunks])
        similarities = chunk_vectors @ query_vector

        scored = [
            _chunk(
                chunk["path"],
                chunk["start_line"],
                chunk["end_line"],
                chunk["text"],
                float(score),
                chunk["level"],
            )
            for chunk, score in zip(all_chunks, similarities)
        ]
        scored.sort(key=lambda item: -item["similarity"])

        pool = [
            item for item in scored
            if item["similarity"] >= self.RELEVANCE_FLOOR
        ]
        candidate_pool = pool[:max(self.ELBOW_MAX_KEEP * 4, 200)]

        keep = self._elbow_cut(
            np.asarray(
                [item["similarity"] for item in candidate_pool],
                dtype=np.float32,
            )
        )
        selected = candidate_pool[:keep]

        if selected:
            self._log(
                f"[select] adaptive keep={len(selected)} "
                f"(best={selected[0]['similarity']:.3f} "
                f"last={selected[-1]['similarity']:.3f})"
            )
        else:
            self._log(
                f"[select] no hits above relevance floor "
                f"{self.RELEVANCE_FLOOR:.3f}"
            )
            return []

        results = self._expand_hits(selected, root_path)
        return self._consolidate_files(results, root_path)


# ---------- compact CLI rendering ----------


def _line_label(start: int, end: int) -> str:
    return f"L{start}" if start == end else f"L{start}-L{end}"


def _print_trimmed_lines(lines: list[str], head: int, tail: int) -> None:
    """Print a long matched fragment without dumping its entire body."""
    if len(lines) <= head + tail:
        print("\n".join(lines))
        return

    print("\n".join(lines[:head]))
    print("...")
    print("\n".join(lines[-tail:]))


def _located_match_groups(item: dict) -> list[dict]:
    """Convert absolute match lines to offsets and group overlapping hits."""
    block_start = item["start_line"]
    block_text = item.get("expanded") or item.get("text", "")
    block_lines = block_text.splitlines()
    located = []

    for match in item.get("matches", []):
        start = match["start_line"] - block_start
        end = match["end_line"] - block_start + 1
        start = max(0, start)
        end = min(len(block_lines), end)

        if start >= end:
            continue

        located.append((start, end, match))

    located.sort(key=lambda part: (part[0], part[1]))
    groups = []

    for start, end, match in located:
        if groups and start <= groups[-1]["end"]:
            groups[-1]["end"] = max(groups[-1]["end"], end)
            groups[-1]["matches"].append(match)
        else:
            groups.append({
                "start": start,
                "end": end,
                "matches": [match],
            })

    return groups


def _print_expanded_result(item: dict) -> None:
    """Print an expanded result inside a Unicode document frame."""
    expanded = item.get("expanded") or item.get("text", "")
    lines = expanded.splitlines()
    if not lines:
        return

    groups = _located_match_groups(item)

    label = f" {item['path']} L{item['start_line']}-{item['end_line']} "
    width = max(60, len(label) + 4)

    print()
    print("┌─" + label + "─" * (width - len(label) - 3))

    def emit(line: str = "") -> None:
        print("│ " + line)

    if not groups:
        for line in lines:
            emit(line)
    else:
        cursor = 0

        head_end = min(Fishtext.OUTPUT_HEAD_LINES, groups[0]["start"])
        for line in lines[:head_end]:
            emit(line)
        cursor = head_end

        for group in groups:
            if group["start"] > cursor:
                emit("...")

            matched_lines = lines[group["start"]:group["end"]]
            matched_text = "\n".join(matched_lines)

            if (
                len(matched_lines) > Fishtext.OUTPUT_MATCH_MAX_LINES
                or len(matched_text) > Fishtext.OUTPUT_MATCH_MAX_CHARS
            ):
                for line in matched_lines[:Fishtext.OUTPUT_HEAD_LINES]:
                    emit(line)
                emit("...")
                for line in matched_lines[-Fishtext.OUTPUT_TAIL_LINES:]:
                    emit(line)
            else:
                for line in matched_lines:
                    emit(line)

            cursor = max(cursor, group["end"])

        tail_start = max(
            cursor,
            len(lines) - Fishtext.OUTPUT_TAIL_LINES,
        )

        if tail_start > cursor:
            emit("...")

        for line in lines[tail_start:]:
            emit(line)

    print("└" + "─" * (width - 1))


def _print_results(results: list[dict]) -> None:
    """Print one concise, deduplicated excerpt for each expanded result."""
    for index, result in enumerate(results):
        if index:
            print()
        _print_expanded_result(result)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Semantic search over text files. Returns unique expanded "
            "contexts with exact matching fragments."
        )
    )
    parser.add_argument("query", help="What to find")
    parser.add_argument(
        "--input",
        default=".",
        help="Root directory (default: .)",
    )
    parser.add_argument(
        "-r",
        "--recursive",
        action="store_true",
        help="Search subdirectories recursively",
    )
    parser.add_argument(
        "-a",
        "--hidden",
        action="store_true",
        help="Include hidden files and directories",
    )
    parser.add_argument(
        "--model",
        default=Fishtext.DEFAULT_MODEL,
        help=(
            "model2vec model ID "
            "(blink-8M, blink-multilingual-64M, blink-code-16M, "
            "shimmer, shimmer-multilingual) "
            f"(default: {Fishtext.DEFAULT_MODEL})"
        ),
    )
    parser.add_argument(
        "--llm-url",
        default=os.getenv("LOCAL_LLM_URL", ""),
        help="OpenAI-compatible base URL for query expansion",
    )
    parser.add_argument(
        "--llm-model",
        default=Fishtext.DEFAULT_LLM_MODEL,
        help=f"LLM model name (default: {Fishtext.DEFAULT_LLM_MODEL})",
    )
    parser.add_argument(
        "--max-file-size-mib",
        type=float,
        default=Fishtext.MAX_FILE_SIZE_MIB,
        help=(
            "Skip files larger than this size in MiB "
            f"(default: {Fishtext.MAX_FILE_SIZE_MIB})"
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print query hints and search diagnostics to stderr",
    )

    args = parser.parse_args()

    try:
        searcher = Fishtext(
            model=args.model,
            llm_url=args.llm_url,
            llm_model=args.llm_model,
            max_file_size_mib=args.max_file_size_mib,
            include_hidden=args.hidden,
            verbose=args.verbose,
        )
        results = searcher.search(
            query=args.query,
            root=args.input,
            recursive=args.recursive,
        )
    except (ValueError, NotADirectoryError) as exc:
        parser.error(str(exc))

    if not results:
        print("No relevant results.")
        return

    _print_results(results)


if __name__ == "__main__":
    main()