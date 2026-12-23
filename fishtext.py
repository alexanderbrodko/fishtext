#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fishtext.py - semantic search over text files.

Model: model2vec static embeddings (default: minishlab/blink-multilingual-64M).

Chunking: three levels, all candidates in one pool:
  - line      : every non-blank line
  - paragraph : groups separated by blank lines
  - block     : groups separated by indentation drops

Adaptive mode (default): the number of results and their size are chosen
automatically -- no --top / --threshold needed, just pass a query.
  - Every chunk level (line / paragraph / block) is scored; when a hit is
    only a fragment (e.g. a function name / single line), the tool tries to
    "grab" the enclosing paragraph or indentation block instead, falling
    back to the smaller chunk only if expanding would drop similarity too
    much (adaptive expansion with a similarity-drop tolerance).
  - The cut-off is relative to the best hit (elbow detection over the
    sorted similarities), so relevant chunks are selected on their own.
  - --top N still works as an optional cap; --mode all keeps the old
    absolute-threshold behaviour.

Search merges overlapping/nearby chunks within each file back into a single
range (filling intermediate lines from disk) and returns results grouped by
file: files ordered by best similarity, chunks within file by line.

CLI:
    fishtext.py "query"                    # adaptive, everything automatic
    fishtext.py "query" -r
    fishtext.py "query" -t 10              # optional cap
    fishtext.py "query" --expand-drop 0.08 # stricter expansion fallback
    fishtext.py "query" --mode all -s 0.5  # legacy absolute threshold

Library:
    from fishtext import Fishtext, Chunk
    e = Fishtext()
    for c in e.search("query", root="."):   # adaptive
        print(c.path, c.start_line, c.end_line, c.similarity)
"""

import os
import sys
import argparse
from pathlib import Path
from dataclasses import dataclass
from collections import defaultdict
from typing import Optional

import numpy as np


@dataclass
class Chunk:
    path: str
    start_line: int
    end_line: int
    text: str
    similarity: float = 0.0
    level: str = ""          # "line" | "paragraph" | "block" | "merged"


class Fishtext:
    """Semantic search over text files via model2vec static embeddings."""

    DEFAULT_MODEL = "minishlab/blink-multilingual-64M"
    DEFAULT_THRESHOLD = 0.50
    DEFAULT_LLM_MODEL = "default"
    DEFAULT_MERGE_GAP = 3

    # Adaptive mode tuning (all relative to the best hit, so no absolute
    # threshold has to be guessed per model / corpus).
    EXPAND_DROP = 0.05        # max similarity drop when expanding a chunk
    EXPAND_ABS_FLOOR = 0.30   # never expand below this absolute similarity
    EXPAND_MAX_LINES = 80     # never expand into chunks longer than this
    ELBOW_RATIO = 0.75        # keep hits >= ratio * best similarity
    ELBOW_GAP = 0.08          # ... or stop at a gap this large in the tail
    ELBOW_MIN_KEEP = 3        # always keep at least this many top hits
    ELBOW_MAX_KEEP = 50       # ... but never more than this
    RELEVANCE_FLOOR = 0.25    # adaptive mode drops everything below this
                              # absolute similarity (no relevant material)

    MIN_CHUNK_CHARS = 20
    MAX_FILE_SIZE_MIB = 1.0

    TARGET_HINTS = 10
    MAX_ATTEMPTS = 20
    MIN_HINT_LEN = 5
    SEARCH_TEMP = 0.7
    LLM_TIMEOUT = 30.0

    SEARCH_PROMPTS = [
        "What exactly does the user want to find? Describe it in one concise phrase.",
        "Rewrite the task as a short search query.",
        "What are the key concepts, terms, or entities in this request?",
        "What is the main subject or topic being described?",
        "What problem, behavior, or question is being described?",
        "What specific thing would be most useful to look up?",
        "List the important keywords from this task.",
        "What related topic or synonym could help find relevant content?",
        "Rephrase the request in your own words as a search phrase.",
        "What would a person search for if they had this task?",
    ]

    def __init__(self,
                 model: str = DEFAULT_MODEL,
                 llm_url: str = "",
                 llm_model: str = DEFAULT_LLM_MODEL,
                 threshold: float = DEFAULT_THRESHOLD,
                 max_file_size_mib: float = MAX_FILE_SIZE_MIB,
                 include_hidden: bool = False,
                 verbose: bool = False,
                 merge_gap: int = DEFAULT_MERGE_GAP,
                 expand_drop: float = EXPAND_DROP):
        self.model = model
        self.llm_url = llm_url
        self.llm_model = llm_model
        self.threshold = threshold
        self.max_file_size_mib = max_file_size_mib
        self.include_hidden = include_hidden
        self.verbose = verbose
        self.merge_gap = merge_gap
        self.expand_drop = expand_drop
        self._embedder = None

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
        except ImportError:
            raise SystemExit("pip install model2vec")
        self._embedder = StaticModel.from_pretrained(self.model)
        self._log(f"[embed] model2vec: {self.model}")
        return self._embedder

    def embed(self, texts: list[str]) -> np.ndarray:
        model = self._load_embedder()
        v = np.asarray(model.encode(texts), dtype=np.float32)
        if v.ndim == 1:
            v = v[None, :]
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return v / n

    # ---------- LLM ----------

    def _make_llm_client(self):
        from openai import OpenAI
        url = self.llm_url.strip().rstrip("/")
        if url.endswith("/chat/completions"):
            url = url[:-len("/chat/completions")]
        if not url.endswith("/v1"):
            url = url + "/v1"
        client = OpenAI(base_url=url, api_key="dummy", timeout=self.LLM_TIMEOUT)
        client.chat.completions.create(
            model=self.llm_model,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=1,
        )
        return client

    def _expand_query(self, task: str) -> list[str]:
        hints: list[str] = [task]
        seen: set[str] = {task.lower()}

        if not self.llm_url:
            return hints

        try:
            client = self._make_llm_client()
        except ImportError:
            print("[llm] paraphrase unavailable (pip install openai)", file=sys.stderr)
            return hints
        except Exception as e:
            print(f"[llm] unavailable: {e}", file=sys.stderr)
            return hints

        attempts = 0
        idx = 0
        while len(hints) < self.TARGET_HINTS and attempts < self.MAX_ATTEMPTS:
            prompt = self.SEARCH_PROMPTS[idx % len(self.SEARCH_PROMPTS)]
            idx += 1
            attempts += 1
            try:
                resp = client.chat.completions.create(
                    model=self.llm_model,
                    messages=[
                        {"role": "user", "content": f"Prompt: `{task}`\n\n{prompt}\n\n"
                            "Write ONLY relevant search query in the language of the prompt:"},
                    ],
                    max_tokens=128,
                    temperature=self.SEARCH_TEMP,
                )
                response = (resp.choices[0].message.content or "").strip()
                self._log(f"+ {response}")
            except Exception as e:
                self._log(f"[expand] LLM error: {e}")
                continue

            response = " ".join(response.split()).strip()
            if len(response) < self.MIN_HINT_LEN:
                continue
            if response.lower() in {"none", "n/a", "na", "null",
                                    "undefined", "unknown", "nothing"}:
                continue
            key = response.lower()
            if key in seen:
                continue
            seen.add(key)
            hints.append(response)

        return hints

    # ---------- file filtering ----------

    @staticmethod
    def _is_binary(path: Path) -> bool:
        try:
            size = path.stat().st_size
            if size == 0:
                return False
            with path.open("rb") as f:
                head = f.read(8192)
                if b"\x00" in head:
                    return True
                if size > 8192:
                    f.seek(size // 2)
                    if b"\x00" in f.read(8192):
                        return True
            return False
        except Exception:
            return True

    def _iter_files(self, root: Path, recursive: bool):
        iterator = root.rglob("*") if recursive else root.iterdir()
        for path in sorted(iterator):
            if not path.is_file():
                continue
            try:
                rel = path.relative_to(root)
            except ValueError:
                continue
            if not self.include_hidden and any(p.startswith(".") for p in rel.parts):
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
        return [(i, i + 1) for i, line in enumerate(lines) if line.strip()]

    @staticmethod
    def _split_paragraphs(lines: list[str]) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        start = 0
        for i, line in enumerate(lines):
            if not line.strip():
                if i > start:
                    ranges.append((start, i))
                start = i + 1
        if start < len(lines):
            ranges.append((start, len(lines)))
        return ranges

    def _split_blocks(self, lines: list[str]) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        start = None
        prev_indent = None
        last_content = None
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            indent = self._indent_of(line)
            if start is None:
                start = i
                prev_indent = indent
                last_content = i
                continue
            if indent < prev_indent:
                ranges.append((start, last_content + 1))
                start = i
            last_content = i
            prev_indent = indent
        if start is not None:
            ranges.append((start, last_content + 1))
        return ranges or [(0, len(lines))]

    def _split_file(self, path: Path, root: Path) -> list[Chunk]:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            return []
        lines = text.splitlines()
        if not lines:
            return []
        rel_path = str(path.relative_to(root))
        result: list[Chunk] = []
        seen: set[tuple[str, int, int]] = set()

        def emit(start: int, end: int, level: str) -> None:
            key = (rel_path, start + 1, end)
            if key in seen:
                return
            body = "\n".join(lines[start:end])
            if len(body.strip()) < self.MIN_CHUNK_CHARS:
                return
            seen.add(key)
            result.append(Chunk(rel_path, start + 1, end, body, 0.0, level))

        for s, e in self._split_lines(lines):
            emit(s, e, "line")
        for s, e in self._split_paragraphs(lines):
            emit(s, e, "paragraph")
        for s, e in self._split_blocks(lines):
            emit(s, e, "block")

        return result

    # ---------- adaptive expansion ----------

    def _expand_hits(self, scored: list[Chunk], root_path: Path) -> list[Chunk]:
        """
        Try to replace every hit with a bigger chunk that contains it
        (line -> paragraph -> block), but only if the similarity of the
        bigger chunk does not drop too much.  This way a hit like a bare
        function-name line turns into the whole indented block / paragraph,
        while a truly isolated line keeps its tight context.

        Container chunks are looked up on disk (not just in the scored
        pool), so an expansion candidate is always available for checking
        its similarity against the drop tolerance.
        """
        by_path: dict[str, list[Chunk]] = defaultdict(list)
        for c in scored:
            by_path[c.path].append(c)

        out: list[Chunk] = []
        for path, group in by_path.items():
            lines_map: dict[tuple[int, str], Chunk] = {}
            for c in group:
                lines_map[(c.start_line, c.level)] = c

            file_text_cache: Optional[list[str]] = None

            def containers(start_line: int) -> tuple[Optional[Chunk], Optional[Chunk]]:
                """(paragraph, block) chunks containing start_line."""
                nonlocal file_text_cache
                p = lines_map.get((start_line, "paragraph"))
                b = lines_map.get((start_line, "block"))
                if p is None or b is None:
                    if file_text_cache is None:
                        try:
                            file_text_cache = (root_path / path).read_text(
                                encoding="utf-8", errors="ignore").splitlines()
                        except Exception:
                            file_text_cache = []
                    if file_text_cache:
                        idx = start_line - 1
                        if p is None:
                            for s, e in self._split_paragraphs(file_text_cache):
                                if s <= idx < e:
                                    p = self._make_chunk(path, s, e,
                                                         file_text_cache)
                                    break
                        if b is None:
                            for s, e in self._split_blocks(file_text_cache):
                                if s <= idx < e:
                                    b = self._make_chunk(path, s, e,
                                                         file_text_cache)
                                    break
                return p, b

            def accept(c: Optional[Chunk]) -> bool:
                if c is None:
                    return False
                if c.similarity == 0.0:
                    # Freshly built container not in the scored pool yet:
                    # embed it now so the drop check below is meaningful.
                    v = self.embed([c.text])[0]
                    c.similarity = float(v @ self._last_qvec)
                # Bigger chunk must stay relevant on its own...
                if (c.similarity < self.EXPAND_ABS_FLOOR
                        or (c.end_line - c.start_line + 1) > self.EXPAND_MAX_LINES):
                    return False
                # ... and must not dilute the hit's similarity too much.
                return c.similarity >= base.similarity - self.expand_drop

            for c in sorted(group, key=lambda x: x.start_line):
                best = c
                base = c  # similarity reference for the drop check
                if c.level == "line":
                    p, b = containers(c.start_line)
                    # Prefer the biggest container whose similarity does not
                    # drop too much: block first, then paragraph, else line.
                    if accept(b):
                        best = b
                    elif accept(p):
                        best = p
                elif c.level == "paragraph":
                    _, b = containers(c.start_line)
                    if accept(b):
                        best = b

                if best is not c:
                    self._log(f"[expand] {path}:{c.start_line} "
                              f"{c.level} -> {best.level} "
                              f"({c.similarity:.3f} -> {best.similarity:.3f})")
                out.append(best)

        # Score freshly built container chunks we had no similarity for.
        need_embed = [c for c in out if c.similarity == 0.0]
        if need_embed:
            embs = self.embed([c.text for c in need_embed])
            for c, s in zip(need_embed, embs @ self._last_qvec):
                c.similarity = float(s)

        # Chunks fully contained in a kept one are redundant; but if the
        # smaller chunk is clearly more relevant than its container, keep
        # the tight version instead of the diluted big one.
        out.sort(key=lambda c: (-c.similarity, c.start_line))
        kept: list[Chunk] = []
        for c in out:
            container = next(
                (k for k in kept if k.path == c.path
                 and k.start_line <= c.start_line
                 and c.end_line <= k.end_line), None)
            if container is None:
                kept.append(c)
            elif c.similarity >= container.similarity + self.expand_drop:
                kept.remove(container)
                kept.append(c)
        return kept

    def _make_chunk(self, rel_path: str, start: int, end: int,
                    lines: list[str]) -> Optional[Chunk]:
        body = "\n".join(lines[start:end])
        if len(body.strip()) < self.MIN_CHUNK_CHARS:
            return None
        return Chunk(rel_path, start + 1, end, body, 0.0, "container")

    # ---------- merging ----------

    def _merge_results(self, chunks: list[Chunk], root: Path,
                       gap: int) -> list[Chunk]:
        """
        Merge overlapping/nearby chunks within each file. Intermediate lines
        are pulled from disk so the merged text is contiguous.

        Returns chunks grouped by file: files ordered by best similarity
        within them, chunks within file ordered by start_line.
        """
        if not chunks:
            return []

        by_path: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            by_path[c.path].append(c)

        file_order = sorted(by_path.keys(),
                            key=lambda p: -max(c.similarity for c in by_path[p]))

        out: list[Chunk] = []
        for path in file_order:
            group_chunks = by_path[path]
            group_chunks.sort(key=lambda c: c.start_line)

            groups: list[list[Chunk]] = []
            for c in group_chunks:
                if groups and c.start_line <= groups[-1][-1].end_line + 1 + gap:
                    groups[-1].append(c)
                else:
                    groups.append([c])

            needs_file = any(len(g) > 1 for g in groups)
            file_lines: Optional[list[str]] = None
            if needs_file:
                try:
                    file_lines = (root / path).read_text(
                        encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    file_lines = None

            for group in groups:
                if len(group) == 1:
                    out.append(group[0])
                    continue

                start = min(c.start_line for c in group)
                end = max(c.end_line for c in group)
                sim = max(c.similarity for c in group)

                if file_lines is not None and 1 <= start <= end <= len(file_lines):
                    text = "\n".join(file_lines[start - 1:end])
                else:
                    text = "\n".join(c.text for c in group)

                out.append(Chunk(
                    path=path,
                    start_line=start,
                    end_line=end,
                    text=text,
                    similarity=sim,
                    level="merged",
                ))

        return out

    # ---------- adaptive selection ----------

    def _elbow_cut(self, sims: np.ndarray) -> int:
        """
        Number of top hits to keep when no --top / --threshold is given.
        Everything is relative to the best hit, so it adapts to the model's
        similarity scale and to how well the corpus matches the query:
          - keep hits with sim >= ELBOW_RATIO * best
          - but also stop early at a big gap (the "elbow") in the tail
          - never fewer than ELBOW_MIN_KEEP, never more than ELBOW_MAX_KEEP
        """
        n = len(sims)
        if n == 0:
            return 0
        best = float(sims[0])
        ratio_floor = best * self.ELBOW_RATIO
        keep = min(n, max(self.ELBOW_MIN_KEEP, 1))
        for i in range(1, min(n, self.ELBOW_MAX_KEEP)):
            if sims[i] < ratio_floor:
                break
            if i >= self.ELBOW_MIN_KEEP and sims[i - 1] - sims[i] > self.ELBOW_GAP:
                break
            keep = i + 1
        return keep

    # ---------- public API ----------

    def search(self,
               query: str,
               root: str = ".",
               top: Optional[int] = None,
               threshold: Optional[float] = None,
               recursive: bool = False,
               merge: bool = True,
               merge_gap: Optional[int] = None,
               mode: str = "adaptive",
               expand: bool = True) -> list[Chunk]:
        """
        Search for chunks matching query.

        mode="adaptive" (default): neither ``top`` nor ``threshold`` are
        required -- the cut-off point is derived from the score distribution
        (relative to the best hit), and every hit is greedily expanded to its
        enclosing paragraph / indentation block unless that would drop the
        similarity too much.  ``top`` may still be passed as an optional cap.

        mode="all": legacy behaviour -- absolute threshold (or plain top-N).

        Returns chunks grouped by file: files ordered by best similarity,
        chunks within file ordered by start_line. With merge=True (default),
        overlapping/nearby chunks within a file are combined into one range
        with intermediate lines filled from disk.
        """
        if merge_gap is None:
            merge_gap = self.merge_gap

        hints = self._expand_query(query)
        if not hints:
            return []
        self._log(f"[query] {len(hints)} hints")

        hint_embs = self.embed(hints)
        qvec = hint_embs.mean(axis=0)
        qvec = qvec / max(float(np.linalg.norm(qvec)), 1e-12)
        self._last_qvec = qvec

        root_path = Path(root).resolve()
        all_chunks: list[Chunk] = []
        for path in self._iter_files(root_path, recursive):
            all_chunks.extend(self._split_file(path, root_path))
        if not all_chunks:
            return []

        counts = defaultdict(int)
        for c in all_chunks:
            counts[c.level] += 1
        self._log(f"[index] {len(all_chunks)} chunks "
                  f"(line={counts['line']}, "
                  f"paragraph={counts['paragraph']}, "
                  f"block={counts['block']})")

        embs = self.embed([c.text for c in all_chunks])
        sims = embs @ qvec

        scored = [Chunk(c.path, c.start_line, c.end_line, c.text,
                        float(s), c.level)
                  for c, s in zip(all_chunks, sims)]
        scored.sort(key=lambda c: -c.similarity)

        if mode == "adaptive":
            # Score the whole pool once, pick the relevant part adaptively,
            # then grow each hit to its paragraph / block where possible.
            pool = [c for c in scored if c.similarity >= self.RELEVANCE_FLOOR]
            candidate_pool = pool[:max(self.ELBOW_MAX_KEEP * 4, 200)]
            selected = (self._expand_hits(candidate_pool, root_path)
                        if expand else list(candidate_pool))
            selected.sort(key=lambda c: -c.similarity)
            keep = self._elbow_cut(np.array([c.similarity for c in selected]))
            if top is not None:
                keep = min(keep, top)
            selected = selected[:keep]
            self._log(f"[select] adaptive keep={keep} "
                      f"(best={selected[0].similarity:.3f} "
                      f"last={selected[-1].similarity:.3f})"
                      if selected else "[select] adaptive keep=0")
        elif top is not None:
            selected = scored[:top]
        else:
            if threshold is None:
                threshold = self.threshold
            selected = [c for c in scored if c.similarity >= threshold]
            if not selected:
                # Nothing crossed the absolute bar: fall back to the adaptive
                # elbow so the user still gets the most relevant material.
                self._log(f"[select] nothing above threshold "
                          f"{threshold}, falling back to adaptive elbow")
                selected = self._expand_hits(scored, root_path)
                selected.sort(key=lambda c: -c.similarity)
                selected = selected[:self._elbow_cut(
                    np.array([c.similarity for c in selected]))]

        if merge and selected:
            selected = self._merge_results(selected, root_path, merge_gap)

        return selected

    @classmethod
    def merge_by_path(cls, chunks: list[Chunk]) -> dict[str, str]:
        by_path: dict[str, list[Chunk]] = defaultdict(list)
        for c in chunks:
            by_path[c.path].append(c)
        merged: dict[str, str] = {}
        for path, path_chunks in by_path.items():
            path_chunks.sort(key=lambda c: c.start_line)
            parts: list[str] = []
            prev_end = 0
            for c in path_chunks:
                if c.start_line == prev_end + 1:
                    parts.append(c.text)
                else:
                    parts.append(f"<<< L{c.start_line}-L{c.end_line} >>>\n{c.text}")
                prev_end = c.end_line
            merged[path] = "\n".join(parts)
        return merged


# ---------- CLI ----------

def main():
    ap = argparse.ArgumentParser(
        description="Semantic search over text files (model2vec static embeddings).",
        add_help=False,
    )
    ap.add_argument("--help", action="help", help="Show this help and exit")
    ap.add_argument("query", help="Search query")
    ap.add_argument("--input", default=".", help="Root directory (default: .)")
    ap.add_argument("-t", "--top", type=int, default=None,
                    help="Optional cap on the number of chunks "
                         "(adaptive mode picks the count by itself; "
                         "-t in --mode all means plain top-N)")
    ap.add_argument("-s", "--threshold", type=float,
                    default=Fishtext.DEFAULT_THRESHOLD,
                    help=f"Absolute similarity threshold, only used with "
                         f"--mode all (default: {Fishtext.DEFAULT_THRESHOLD})")
    ap.add_argument("--mode", choices=("adaptive", "all"), default="adaptive",
                    help="adaptive (default): no top/threshold tuning needed - "
                         "cut-off is relative to the best hit and hits are "
                         "expanded to full paragraphs/blocks; "
                         "all: legacy absolute-threshold behaviour")
    ap.add_argument("--expand-drop", type=float, default=Fishtext.EXPAND_DROP,
                    help=f"Max similarity drop tolerated when expanding a hit "
                         f"to its paragraph/block (default: {Fishtext.EXPAND_DROP}; "
                         f"0 disables expansion)")
    ap.add_argument("--model", default=Fishtext.DEFAULT_MODEL,
                    help=f"model2vec model id (default: {Fishtext.DEFAULT_MODEL})")
    ap.add_argument("--llm-url", default=os.getenv("LOCAL_LLM_URL", ""),
                    help="OpenAI-compatible base URL for query expansion. "
                         "Empty = no LLM. Default: $LOCAL_LLM_URL")
    ap.add_argument("--llm-model", default=Fishtext.DEFAULT_LLM_MODEL,
                    help=f"LLM model name (default: {Fishtext.DEFAULT_LLM_MODEL})")
    ap.add_argument("--merge-gap", type=int, default=Fishtext.DEFAULT_MERGE_GAP,
                    help=f"Gap in lines to merge chunks within same file "
                         f"(default: {Fishtext.DEFAULT_MERGE_GAP})")
    ap.add_argument("-r", "--recursive", action="store_true",
                    help="Recurse into subdirectories")
    ap.add_argument("-h", "--hidden", action="store_true",
                    help="Include hidden files (path components starting with '.')")
    ap.add_argument("--max-file-size-mib", type=float,
                    default=Fishtext.MAX_FILE_SIZE_MIB,
                    help=f"Max file size in MiB (default: {Fishtext.MAX_FILE_SIZE_MIB})")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Progress to stderr")
    args = ap.parse_args()

    e = Fishtext(
        model=args.model,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        threshold=args.threshold,
        max_file_size_mib=args.max_file_size_mib,
        include_hidden=args.hidden,
        verbose=args.verbose,
        merge_gap=args.merge_gap,
        expand_drop=args.expand_drop,
    )

    results = e.search(
        query=args.query,
        root=args.input,
        top=args.top,
        threshold=args.threshold,
        recursive=args.recursive,
        mode=args.mode,
        expand=args.expand_drop > 0,
    )

    last_path = None
    for c in results:
        if c.path != last_path:
            print(f"\nFILE {c.path}:")
            last_path = c.path
        if c.start_line != c.end_line:
            print(f"{c.start_line}-{c.end_line}: {c.text}")
        else:
            print(f"{c.start_line}: {c.text}")


if __name__ == "__main__":
    main()
