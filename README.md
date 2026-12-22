# FishText

`pip install fishtext`

**FishText** is a local semantic search engine for text files and documents. Find relevant text by meaning, not just exact keyword matches.

Search conversations, call transcripts, notes, logs, documents, and other text collections using natural language queries.

## Features

- **Semantic text search** — find relevant passages even when they use different words.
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
(venv) user@computer:call_rec$ fishtext "what to buy, cigarettes, shopping, things to get at the store" --top 10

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
    threshold=0.5,
    max_file_size_mib=100,
    include_hidden=False,
    verbose=False,
    merge_gap=2,
)

results = engine.search(
    query="shopping, buying things, what to get at the store",
    root="./call_transcripts",
    top=10, # or threshold=0.5,
    recursive=False,
)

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
4. Relevant fragments are selected according to similarity thresholds.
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

## Keywords

Semantic search, local search, text search, semantic text search, document search, file search, Python search library, local AI, Model2Vec, embeddings, cosine similarity, vector search, text retrieval, information retrieval, natural language search, fuzzy search, transcript search, conversation search, call transcript search, offline search, local document retrieval, LLM query expansion, semantic similarity, text indexing, searchable documents.

## License

See the repository for license information.
