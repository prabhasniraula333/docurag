# Decisions

## Chunk size 800 characters, overlap 150

**Decision:** split each page into chunks of 800 characters with 150 overlap.

**Evidence** (transformer.pdf, 15 questions, top 5, mean reciprocal rank):

| Size / overlap | MRR |
|---|---|
| 300 / 60 | (your number) |
| 500 / 100 | (your number) |
| 650 / 130 | 0.80 |
| 800 / 150 | 0.87 |
| 1000 / 200 | 0.71 |

**Why:** highest MRR. The embedding model reads about 256 word pieces
(roughly 1000 characters), so chunks near that limit lose their tail.

**Limits:** one document and 15 questions, where one question moves MRR by
0.03 to 0.07. Re-check with more documents and after changing the extractor
or the chunker.

## 2. "Not found" threshold 0.20
Chosen from the evaluation: off-topic questions scored at most 0.19, the
weakest real question 0.27. Provisional: three off-topic questions only.

## 3. Language model provider: Gemini free tier behind ask_llm
Chosen because the development laptop (8 GB RAM) is too small for local
models and the Gemini free tier costs nothing. The provider is one function
(ask_gemini), so it can be swapped. Prompts go to Google.