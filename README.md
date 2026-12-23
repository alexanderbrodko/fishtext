# FishText

`pip install fishtext`

<img width="866" height="585" alt="image" src="https://github.com/user-attachments/assets/a144a3de-a7c2-49e5-b514-cc42d8c6dff2" />


**FishText** is a local semantic search tool for text files, documents, source code, and large mixed text collections. It finds information by meaning rather than relying on exact keyword matches. Use it for semantic text search, meaning-based search, natural-language search, vector embedding search, semantic similarity search, and text retrieval across folders and repositories.

Search conversations, call transcripts, notes, logs, documentation, source code, datasets, and other unstructured text. A query can find relevant material even when the source uses different words, different phrasing, different function names, or a different programming language.

FishText is designed for large, heterogeneous corpora: multiple source-code repositories, documentation trees, text archives, transcripts, and datasets can be searched together. It uses lightweight Model2Vec embeddings and cosine similarity to find semantically related lines, paragraphs, and indentation-based code or text blocks.

## Features

- **Semantic search by meaning** — retrieve relevant passages even when they do not contain the exact query words.
- **Natural-language text search** — search with a question, a description, a list of concepts, synonyms, or example phrases.
- **Semantic similarity and cosine similarity** — compare query embeddings with text embeddings to find related meaning and context.
- **Vector embeddings** — represent queries and text fragments as vectors for semantic matching and similarity search.
- **Automatic result selection** — FishText determines which original matches are relevant; there is no fixed `top` count or manually selected similarity threshold to tune.
- **Automatic context expansion** — grow an exact line or paragraph match into a containing paragraph or indentation-based block when the larger context remains relevant.
- **Independent expansion checks** — a rejected small context does not prevent FishText from checking a larger containing block.
- **Deduplicated expanded results** — multiple exact matches that lead to the same expanded block are returned together as one result with a `matches` array.
- **Large-corpus search** — search mixed collections of source code, documentation, logs, notes, transcripts, and datasets.
- **Local search** — the embedding search runs on your machine; an LLM is optional and is used only to expand the query.
- **CLI and Python API** — use FishText from a terminal, script, agent, or local retrieval pipeline.

## Semantic Search, Keyword Search, and Meaning Search

Traditional keyword search looks for exact words and phrases. Semantic search looks for meaning. Keyword search can miss a passage when the same idea is expressed with synonyms, paraphrases, abbreviations, different terminology, or a different function name. Semantic text search uses embeddings and cosine similarity to find passages whose meaning is close to the query.

For example, a query such as:

```text
what to buy, shopping, things to get at the store
```

can find passages about purchases, groceries, picking something up, making a shopping list, or stopping at a store—even when the exact query wording is absent.

Likewise, a technical query such as:

```text
cosine similarity, embeddings, semantic search, meaning analysis, function
```

can find different implementations of vector similarity, embedding comparison, semantic retrieval, and cosine-distance calculations across multiple repositories. The source code does not need to use the same function name or repeat the exact query phrase.

FishText is intended for searching large collections of unstructured or mixed-format text where one concept can be described in many different ways. It combines semantic search, vector embeddings, cosine similarity, and context expansion to return useful source passages rather than isolated keyword occurrences.

## Quick Start

Install FishText:

```bash
pip install fishtext
```

Search files in the current directory:

```bash
fishtext "what to buy at the store"
```

Search a directory and all its subdirectories:

```bash
fishtext "shopping, buying things, groceries, things to get at the store" \
  --input ~/Documents/call_transcripts -r
```

Search a large mixed source-code and documentation collection:

```bash
fishtext "cosine similarity, embeddings, semantic search, meaning analysis, function" \
  --input ~/Desktop -r
```

`--input` sets the root directory. Without it, FishText searches the current working directory (`.`). Use `-r` to include subdirectories. The paths printed in the results are relative to the selected root directory.

## Example

Search local call transcripts for conversations about shopping and buying things:

```bash
fishtext "what to buy, cigarettes, shopping, things to get at the store" \
  --input ./call_transcripts -r
```

Example output (shortened):

```text
Call@Angela_20250728.mp3.txt:L1-L12
[L6]
So, I went to the store, bought those... things there, and, uh...
...

Call@Angela_20260905.mp3.txt:L12-L22
...
[ L17 ]
At the store, I also picked up some cutlets, bought cigarettes, and bought some tea.
...

Call@Mom_20261113.mp3.txt:L1-L8
[ L1 ]
Hello? So, did you buy anything? You bought some onions, right?
...
```

The console shows a compact view of each expanded result: the file path and expanded line range, a short beginning, exact matching passages with their original line numbers, and a short ending. Omitted text is represented by `...`. The full expanded text is not truncated in the Python API.

## Automatic Result Selection and Context Expansion

The search pipeline works as follows:

1. Read eligible text files and split them into searchable lines, paragraphs, and indentation-based blocks.
2. Convert the query (and optional query hints) and searchable fragments into normalized Model2Vec embeddings.
3. Compare embeddings using cosine similarity and rank the original matches.
4. Select a relevant group of original matches automatically from the score distribution. FishText does not require a manually chosen result count or absolute similarity threshold.
5. Try to expand each match to its containing paragraph and indentation-based blocks. Each larger candidate is checked against the last accepted context. Rejecting a small paragraph does not block checking a larger containing block, such as a whole function or class.
6. Group identical expanded ranges into one result. The result contains the full expanded text and a `matches` array with every distinct original hit that led to that context.

This means a search can return a complete function, class, indented section, paragraph, or other containing block rather than only the line that matched the query. The grouping is based on the expanded text range, not on merging nearby unrelated hits across an arbitrary line gap.

Block detection is language-agnostic and uses indentation rather than an AST or language-specific parser. It can therefore work with many source-code formats and indented text, while remaining useful for ordinary paragraphs. It is a structural heuristic, not a full parser for every programming language.

## Searching Without an LLM

An LLM is not required for semantic search. Without `--llm-url`, FishText embeds the original query and searches locally using Model2Vec embeddings and cosine similarity.

For a broader search without query expansion, include alternative ways the information might be expressed. A query can contain:

- individual keywords and technical terms;
- short phrases and complete sentences;
- questions and conversational formulations;
- synonyms and alternative names;
- descriptions of what the code or passage does;
- examples of the expected behavior or result.

For example:

```bash
fishtext "buy cigarettes, need to get some cigarettes, stop by the store, shopping list, what should I buy, things to pick up" \
  --input ./call_transcripts -r
```

A varied query can help cover different wording and terminology. The search itself remains a local embedding search; no LLM is needed to rank or retrieve the text.

## Optional LLM Query Expansion

An optional OpenAI-compatible LLM can generate additional search queries, synonyms, alternative terminology, descriptions, and short representative examples from the original request.

**The LLM is used only for query expansion. It does not read the indexed files and does not perform the actual search.** FishText embeds the generated hints together with the original query, then performs the semantic search locally with Model2Vec embeddings and cosine similarity.

Example using a local OpenAI-compatible server:

```bash
fishtext "cosine similarity, embeddings, semantic search, meaning analysis, function" \
  --input ~/Desktop -r \
  --llm-url http://127.0.0.1:9931
```

The server URL can be supplied through `LOCAL_LLM_URL` instead:

```bash
export LOCAL_LLM_URL=http://127.0.0.1:9931
fishtext "semantic search, vector similarity, embedding retrieval" --input ~/projects -r
```

The default LLM model name is `default`. Set another model name when required by your server:

```bash
fishtext "semantic search and cosine similarity" \
  --llm-url http://127.0.0.1:9931 \
  --llm-model your-model-name \
```

If the LLM is unavailable or not configured, FishText falls back to the original query and continues searching.

## Python Library

FishText can be used directly from Python. The API returns a list of dictionaries. Each dictionary represents one unique expanded context and contains the full text plus a list of exact original matches. The result is not a `Chunk` object; use dictionary keys.

```python
from pathlib import Path
from fishtext import Fishtext

MY_QUERY_EXPAND_PROMPTS = [
    'Rephrase this.',
    'Write the meaning.',
    'Write a few samples of this.',
    'What should we search? Write some keywords.',
]

searcher = Fishtext(
    model="minishlab/blink-code-16M",
    llm_url="http://127.0.0.1:9931",  # optional
    llm_model="default",
    query_expand_prompts=MY_QUERY_EXPAND_PROMPTS,
    max_file_size_mib=1.0,
    include_hidden=False,
    verbose=False,
)

results = searcher.search(
    query="cosine similarity, embeddings, semantic search, meaning analysis, function",
    root=str(Path.home() / "projects"),
    recursive=True,
)

for result in results:
    print(result["path"])
    print(result["start_line"], result["end_line"])
    print(result["expanded"])  # full, unshortened context

    for match in result["matches"]:
        print(
            "Exact hit:",
            match["start_line"],
            match["end_line"],
            match["similarity"],
        )
        print(match["text"])
```

### Result Structure

Each result has this shape:

```python
{
    "path": "src/search.py",
    "start_line": 40,             # expanded context start, inclusive
    "end_line": 180,              # expanded context end, inclusive
    "text": "...full expanded text...",
    "expanded": "...full expanded text...",
    "similarity": 0.52,           # best exact-hit similarity in this group
    "expanded_similarity": 0.21,  # similarity of the full expanded context
    "level": "block",
    "match_count": 3,
    "matches": [
        {
            "start_line": 57,     # original exact hit coordinates
            "end_line": 57,
            "text": "...original matching line...",
            "similarity": 0.52,
            "level": "line",
        },
        # Additional distinct exact matches in the same expanded context.
    ],
}
```

Field meanings:

- `path` — file path relative to the search root.
- `start_line`, `end_line` — inclusive line range of the expanded context.
- `expanded` — complete expanded text. This is the main field to pass to an editing agent.
- `text` — compatibility alias containing the same complete expanded text.
- `similarity` — highest similarity among the exact original matches grouped into this result.
- `expanded_similarity` — similarity score of the expanded context as a whole. A large context can have a lower score than its exact matches.
- `level` — type of the final context (`line`, `paragraph`, or `block`).
- `match_count` — number of distinct exact matches grouped into this context.
- `matches` — exact original matching fragments, each with its own inclusive line range, text, similarity, and chunk level.

For an editing agent, pass `expanded` as the source context and `matches` as the locations that explain why the context was retrieved. Several exact matches can point to the same class, function, paragraph, or block; FishText returns that expanded context once, with all those matches attached.

## Command-Line Options

The CLI intentionally keeps the number of tuning options small. Selection and context expansion are automatic.

| Option | Meaning |
|---|---|
| `QUERY` | Natural-language search query; include keywords, synonyms, descriptions, and examples if useful. |
| `--input DIR` | Root directory to search. Defaults to the current directory (`.`). |
| `-r`, `--recursive` | Search subdirectories recursively. |
| `-H`, `--hidden` | Include hidden files and directories. Hidden paths are skipped by default. |
| `--model MODEL` | Model2Vec model ID. Default: `minishlab/blink-code-16M`. |
| `--llm-url URL` | OpenAI-compatible base URL for optional query expansion. |
| `--llm-model NAME` | LLM model name. Default: `default`. |
| `--max-file-size-mib SIZE` | Skip files larger than this size in MiB. Default: `1.0`. |
| `-v`, `--verbose` | Print generated query hints and search diagnostics to stderr. |

### Available models (from model2vec)

| Model                                                                 | Language     | Base model                                                       | Params  | Task             |
|-----------------------------------------------------------------------|--------------|------------------------------------------------------------------|---------|------------------|
| [blink-8M](https://huggingface.co/minishlab/blink-8M)                 | English      | [bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5) | 7.7M    | General          |
| [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | Multilingual | [bge-m3](https://huggingface.co/BAAI/bge-m3)        | 64M     | General          |
| [blink-code-16M](https://huggingface.co/minishlab/blink-code-16M)     | Code         | [CodeRankEmbed](https://huggingface.co/nomic-ai/CodeRankEmbed)   | 16M     | Code             |
| [shimmer](https://huggingface.co/minishlab/shimmer)                     | English      | [blink-8M](https://huggingface.co/minishlab/blink-8M)            | 76k     | Sparse retrieval |
| [shimmer-multilingual](https://huggingface.co/minishlab/shimmer-multilingual) | Multilingual | [blink-multilingual-64M](https://huggingface.co/minishlab/blink-multilingual-64M) | 3.0M    | Sparse retrieval |

### File Selection Notes

- By default, FishText searches files directly inside the input directory. Add `-r` to search recursively.
- Hidden files and directories are skipped unless `-H` is supplied.
- Binary files are skipped using a simple null-byte check.
- Files larger than `--max-file-size-mib` are skipped. Increase this limit for large text files or datasets.
- FishText searches eligible files in the selected directory tree; it does not automatically apply `.gitignore` rules or detect repository boundaries. Choose `--input` carefully when searching a large machine-wide collection.

## Use Cases

- Search personal call transcripts, meeting transcripts, and conversation archives.
- Find discussions about a topic across thousands of recordings and text files.
- Search notes, personal archives, logs, and documentation by meaning.
- Search large collections of source code across multiple repositories.
- Find an algorithm or implementation even when different projects use different names for the same concept.
- Locate functions, classes, code blocks, and related implementation details using natural-language descriptions.
- Search datasets and unstructured text where relevant information is phrased in many different ways.
- Retrieve expanded source context and exact matching locations for coding agents and editing agents.
- Build local semantic search, vector retrieval, and text-retrieval applications without relying on an external search service.

## How It Works

1. FishText reads eligible text files from the selected directory and splits them into non-empty lines, paragraphs, and indentation-based blocks.
2. The original query is optionally expanded by an OpenAI-compatible LLM into alternative search hints.
3. Model2Vec converts query hints and searchable fragments into normalized vector embeddings.
4. Cosine similarity ranks the fragments by semantic similarity to the combined query vector.
5. An automatic score-distribution cut selects the useful original matches; no fixed result count or absolute threshold is required.
6. Each selected match is tested against its containing paragraph and indentation-based blocks. Expansion is evaluated using the similarity change per added text, and larger containers are still checked when a smaller candidate is rejected.
7. Results that resolve to the same expanded file range and text are grouped into one result. Its `matches` array preserves all distinct original hits.
8. The CLI prints a compact excerpt, while the Python API retains the complete expanded text for applications and agents.

## License

See the repository for license information.
