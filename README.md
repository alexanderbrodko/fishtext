`pip install fishtext`

**FishText** is a local semantic search tool for text files and documents. Find relevant text by meaning, not just exact keyword matches.

Search conversations, call transcripts, notes, logs, documents, and other text collections using natural language queries.

## Features

- **Semantic text search** — find relevant passages even when they use different words.
- **Adaptive result selection** — just pass a query; the tool decides how many chunks to return and how big they should be, no `--top` / `--threshold` tuning required.
- **Automatic context expansion** — a hit like a single line or a function name is greedily grown into its full paragraph or indentation block, unless expanding would drop similarity too much.
- **Local file search** — search through files on your own machine.
- **Model2Vec embeddings** — lightweight semantic text representations.
- **Cosine similarity** — measure semantic similarity between queries and text fragments.
- **Multi-level text segmentation** — search across lines, paragraphs, and larger text blocks.
- **Context merging** — combine nearby relevant fragments into more useful results.
- **Optional LLM query expansion** — generate additional search phrases and paraphrases.
- **CLI and Python API** — use FishText from the command line or integrate it into your own Python projects.

## Semantic Text Search

Traditional keyword search looks for exact words and phrases. Semantic search looks for meaning.

For example, a query like:

`what to buy, shopping, things to get at the store`

can find passages mentioning purchases, groceries, cigarettes, or other shopping-related topics, even when the exact query wording is absent.

FishText is designed for searching large collections of unstructured text where the same idea can be expressed in many different ways.

## Example

Search local call transcripts for conversations about shopping and buying things:

```bash
> fishtext "what to buy, cigarettes, shopping, things to get at the store" --top 10

FILE Call@Angela_20250728.mp3.txt:
6: So, I went to the store, bought those... things there, and, uh...

FILE Call@Angela_20260905.mp3.txt:
17: At the store, I also picked up some cutlets, bought cigarettes, and bought some tea.

FILE Call@Angela_20250901.mp3.txt:
6: I went to the store and bought those pastries... and cigarettes.

FILE Call@Mom_20261113.mp3.txt:
1: Hello? So, did you buy anything? You bought some onions, right?

FILE Call@Angelica_20260323.mp3.txt:
12: Right, I need to head to the store; I should probably buy some cigarettes there.

FILE Call@Mom_20250617.mp3.txt:
177: Dad bought you all some gifts—he got something for you, and something for everyone else too.

FILE Call@Mom_20251101.mp3.txt:
486: Go ahead and buy this, buy everything.

FILE Call@Mom_20251228.mp3.txt:
57: Alright, I’ve made it to the store; I need to buy a cigarette.

FILE Call@Mom_20260626.mp3.txt:
1: Hello. Did you buy the sugar, Sang? Did you buy the sugar? You did? Listen, Sang—one more thing. I need you to—let’s agree on this in advance—book a hotel room for me in Vologda for next week.

FILE Call@Angela_20251122.mp3.txt:
5: Could you please write down what I should buy? I’ll stop by and pick it up.
```

## Adaptive Mode (Default)

By default you just pass a query and FishText returns the relevant chunks — no parameters to tune:

```bash
fishtext "what to buy at the store"
```

How it decides on its own:

- **How many chunks** — instead of a fixed `--top N` or a hand-picked `--threshold`, the cut-off is derived from the score distribution relative to the best hit (hits are kept while they stay close to the top score, and the selection stops early at a large gap in the tail). If nothing in the corpus is remotely relevant, you get nothing rather than noise.
- **How big each chunk is** — every hit is greedily expanded to its enclosing paragraph or indentation block (line → paragraph → block). The expansion is checked against similarity: if growing the chunk makes it noticeably less focused on the query (drop beyond `--expand-drop`), the tool keeps the tighter chunk. This way you get full functions/indented blocks or whole paragraphs instead of a bare function name or a single sentence.

Optional knobs (all have sensible defaults):

| Flag | Meaning |
|---|---|
| `-t / --top N` | Optional cap on the number of returned chunks; adaptive mode still picks fewer if relevance drops off. |
| `--expand-drop X` | Max similarity drop tolerated when expanding a hit to a bigger chunk (default 0.05; `0` disables expansion). |
| `--mode all` | Legacy behaviour with an absolute `-s / --threshold`. |
| `--merge-gap N` | Line gap within which nearby hits in one file are merged into a single range. |

## Searching Without an LLM

FishText does not require an LLM to perform semantic search.

For the best results without LLM query expansion, provide multiple examples of what you are looking for. You can use any format:

- Individual keywords
- Short phrases
- Complete sentences
- Questions
- Conversational expressions
- Synonyms and alternative formulations
- Examples of how the same idea might appear in real conversations

For example:

```bash
fishtext "buy cigarettes, need to get some cigarettes, stop by the store, shopping list, what should I buy, things to pick up" --top 10
```

The more varied and representative the examples are, the better the search can cover different ways of expressing the same idea.

## Optional LLM Query Expansion

An LLM can automatically generate additional search phrases and paraphrases from the original query.

**The LLM is used only for query expansion. It does not perform the actual search.**

The actual search is performed locally using semantic embeddings and similarity matching.

This means:

- Search works without an LLM.
- An LLM is optional.
- If the LLM is unavailable, the search can still return results.
- Without an LLM, you can manually provide multiple query examples instead.

Example:

```bash
fishtext "what to buy, shopping" --top 10 --llm-url http://127.0.0.1:9931
```

## Python Library

FishText can also be used as a Python library.

```python
from fishtext import Fishtext, Chunk

engine = Fishtext(
    model="your-model",
    llm_url="http://127.0.0.1:9931",
    llm_model="your-llm-model",
    threshold=0.5,           # only used with mode="all"
    max_file_size_mib=100,
    include_hidden=False,
    verbose=False,
    merge_gap=2,
    expand_drop=0.05,        # similarity drop tolerated when expanding chunks
)

# Adaptive mode by default: no top/threshold needed.
results = engine.search(
    query="shopping, buying things, what to get at the store",
    root="./call_transcripts",
    recursive=False,
)

# Optional overrides:
# results = engine.search(query, root=".", top=10)          # cap the count
# results = engine.search(query, root=".", mode="all", threshold=0.5)  # legacy

last_path = None

for chunk in results:
    if chunk.path != last_path:
        print(f"\nFILE {chunk.path}:")
        last_path = chunk.path

    if chunk.start_line != chunk.end_line:
        print(f"{chunk.start_line}-{chunk.end_line}: {chunk.text}")
    else:
        print(f"{chunk.start_line}: {chunk.text}")
```

The search method returns matching text chunks with their source paths, line ranges, and text content.

You can use these results in your own Python applications, scripts, document processing pipelines, and local search tools.

## How It Works

1. Text files are read and divided into searchable segments.
2. Text segments are converted into semantic embeddings.
3. The query is compared with the indexed text using cosine similarity.
4. In adaptive mode, relevant fragments are selected automatically: the cut-off point is found relative to the best hit (no threshold tuning), and each hit is expanded to its full paragraph or indentation block as long as similarity does not drop too much.
5. Nearby matching fragments can be merged to preserve context.
6. Results are returned with source file paths and line numbers.

## Use Cases

- Search personal call transcripts.
- Find conversations about specific topics across thousands of recordings.
- Search notes and personal archives.
- Find information in large collections of text files.
- Retrieve relevant passages from logs and documents.
- Build local semantic search tools and applications.
- Search unstructured text without relying on exact keywords.

## License

See the repository for license information.
