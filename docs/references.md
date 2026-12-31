# References

Papers and documentation that shaped design decisions in this project. Each entry says what was taken from it.
"Read" says how closely it was checked: *full* means the paper was read, *docs* means official documentation, *not read* means only a search summary was seen.
Local copies of the papers are kept in `papers/` (git-ignored, not redistributed).

## Aspect discovery

**TopicGPT: A Prompt-based Topic Modeling Framework**
Chau Minh Pham, Alexander Hoyle, Simeng Sun, Philip Resnik, Mohit Iyyer. NAACL 2024. [arXiv:2311.01449](https://arxiv.org/abs/2311.01449) · [code](https://github.com/chtmp223/topicGPT) · Read: full (main paper, not appendices)
- Generation (§3.1): the LLM sees one document and the current topic list, and either reuses a topic or adds a new one. The list starts with 2 human-written example topics that only show the format; they need not be data-specific. Adding 5 example topics instead of 2 gave the worst result (§5.2), so keep it to 2-3.
- Each topic is a short label plus a one-sentence description (§3.1). The generation prompt (Appendix) says: if a duplicate or relevant topic already exists, return it; add a new topic only otherwise. This is the reuse-first rule used in this project.
- Run generation on a sample and stop when no new topics appear for a while (they suggest e.g. 200 documents on large corpora; §4.3).
- Refinement (§3.1): find topic pairs with embedding cosine similarity ≥ 0.5, ask the LLM to merge near-duplicates, then drop topics generated less often than a threshold (try several thresholds so rare but important topics survive).
- Assignment (§3.2): give the final list to the LLM, assign one or more topics per document with a supporting quote; a parser catches invalid answers and the LLM is asked again (self-correction). Multi-label assignment is recommended (§5.1).
- Self-correction (§3.2): a parser flags invalid or hallucinated answers; the LLM gets the document plus the error type and answers again.
- Evaluation: alignment with human labels (purity, ARI, NMI), three annotators mapping each generated topic to a ground-truth class or a "misaligned" type, and stability across prompt and sample changes. Two runs with identical settings still differed slightly (API non-determinism).
- Temperature 0 (§4.4). Shuffling the document order or using another sample changed results little (Table 2).
- Warning (§5.4): weaker models failed at generation. Mistral-7B produced 1,418 topics and GPT-3.5 produced 151, mostly overly specific; only GPT-4 worked well. Assignment worked with the weaker models. Our model must be checked for this.

**TnT-LLM: Text Mining at Scale with Large Language Models**
Mengting Wan et al. (Microsoft). KDD 2024. [arXiv:2403.12173](https://arxiv.org/abs/2403.12173) · Read: main text and Appendix A-C (not the prompt templates in Appendix D)
- Two phases (§3): (1) build a label taxonomy with an LLM, (2) freeze it and classify every text against it.
- Taxonomy generation (§3.1): summarize each text, then split the summaries into minibatches; one prompt creates a first taxonomy, an update prompt revises it on each new minibatch, a review prompt checks the final one. Every prompt states the use case, the output format, the target number of labels and words per label.
- Hierarchy: rerun the taxonomy step inside each group to get finer labels.
- Before classification, a "lightweight human calibration" made the labels clearer, with added examples (§5.3, Appendix A).
- Coverage check (§4.1): the assignment prompt has an "Other"/"Undefined" option by design; the share of texts that land there measures how well the taxonomy covers the data.
- Label accuracy (§4.1): for each text, a rater picks between the assigned label and a random other label from the taxonomy.

**Clio: Privacy-Preserving Insights into Real-World AI Use**
Alex Tamkin et al. (Anthropic). 2024 preprint. [arXiv:2412.13678](https://arxiv.org/abs/2412.13678) · Read: §1-2, Appendix B, C.1-C.2, G.1-G.7
- Pipeline (§2.2, App. G): an LLM extracts a short summary per item, summaries are embedded (all-mpnet-base-v2) and clustered with k-means, then an LLM names each cluster from in-cluster examples plus nearby out-of-cluster examples (so the name says what makes the cluster different).
- Hierarchy (App. G.7): broad parents are built bottom-up. Cluster names are grouped into neighbourhoods; the LLM proposes parent names, removes duplicates across neighbourhoods, assigns every child cluster to one parent, then renames each parent from its children. The authors tried HDBSCAN and agglomerative clustering for this step and found them worse than the LLM-based approach (no numbers given).
- Validation (App. C): manual review of assignments (about 3% of items per cluster did not clearly belong) and a synthetic test where known categories are rebuilt (94% accuracy).

## Restaurant aspect categories

**SemEval-2015 Task 12, Restaurant Reviews Annotation Guidelines**
Maria Pontiki et al. 2015. [PDF](http://alt.qcri.org/semeval2015/task12/data/uploads/semeval2015_absa_restaurants_annotationguidelines.pdf) · [task page](https://alt.qcri.org/semeval2015/task12/) · Read: full (5 pages)
- Aspect category = entity # attribute. Entities: FOOD, DRINKS, SERVICE, AMBIENCE, LOCATION, RESTAURANT. Attributes: GENERAL, PRICES, QUALITY, STYLE&OPTIONS, MISCELLANEOUS.
- FOOD covers food in general *and specific dishes* ("The pizza was great" = FOOD#QUALITY). Menu variety and portion size = FOOD#STYLE&OPTIONS.
- SERVICE covers staff attitude, promptness, wait time, food preparation, takeout, and things not brought ("I've waited over one hour for food", "They never brought us complimentary noodles, ignored repeated requests for sugar" = SERVICE#GENERAL). "Fast seating" = SERVICE.
- RESTAURANT#GENERAL = verdicts on the place as a whole ("Avoid this place!", "Everything was wonderful"). Close to our `overall`.
- Labels are given per sentence but "taking into account the context of the whole review".
- One sentence can get several categories ("the food here is rather good, but only if you like to wait for it" = FOOD and SERVICE).
- Comparisons with other restaurants are out of scope in SemEval (we label them; see our labelling rules).

## Aspect-based sentiment with LLMs

**Large Language Models for Aspect-Based Sentiment Analysis**
Paul F. Simmering, Paavo Huoviala. 2023 preprint. [arXiv:2310.18025](https://arxiv.org/abs/2310.18025) · Read: full
- SemEval-2014 restaurant and laptop reviews, GPT-3.5 and GPT-4.
- Detailed task descriptions beat a one-sentence prompt (GPT-3.5 zero-shot F1 64.4 vs 46.6, Table 2).
- Examples: small gain for GPT-3.5 (64.4 to 65.7 with 6 examples); 6 examples beat 10, the extra "hard" examples did not help. GPT-4 gained a lot (57.6 zero-shot to 71.3).
- Where examples go (§2.2.3): for GPT-3.5, examples in the system message helped (64.3 to 65.7), examples as user/assistant turns hurt (64.3 to 60.0). GPT-4 benefited from both.
- Temperature 0; output format enforced with a JSON schema.
- SemEval-2014 has a fourth polarity label, *conflict*, for an aspect with both positive and negative opinions in the same text; the authors removed those examples. Basis for our "mixed" value when one review has both signs for one aspect.
- Error analysis (§3.3) splits wrong predictions into: aspect not in the human labels, wrong polarity, wrong aspect boundaries, and made-up terms not found in the text. Used as the error categories for our 25-review comparison.
- Errors: all models under-predict *neutral*. Non-fine-tuned models often extract sensible terms that break benchmark rules (e.g. abstract terms like "speed" from "It is extremely fast"), which the authors note can be useful in real applications.

**A Comprehensive Evaluation of Large Language Models on Aspect-Based Sentiment Analysis**
Changzhi Zhou, Dandan Song, et al. 2024 preprint. [arXiv:2412.02279](https://arxiv.org/abs/2412.02279) · Read: full (main text)
- 13 SemEval-based datasets, 8 subtasks, 6 LLMs.
- Zero-shot LLMs are already strong. Randomly chosen examples help little and sometimes hurt; examples chosen to be similar to the input (BM25 keyword or SimCSE embedding similarity) help more, and combining both helps most.
- More examples can make some models (LLaMA3) worse.

**Aspect–Sentiment Quad Prediction with Distilled Large Language Models**
Filippos Ventirozos, Peter Appleby, Matthew Shardlow. RANLP 2025, pp. 1309–1319. Read: full (main text)
- GPT-4o, Gemini 2.0 Flash, Qwen3-30B-A3B on restaurant, hotel, food, laptop and shoe reviews.
- Examples as chat turns (multi-turn) beat examples in one prompt: about +21% F1 for Qwen, +14% for Gemini, no real difference for GPT-4o (§3.2). This is the opposite of Simmering & Huoviala's GPT-3.5 result, so the best placement depends on the model.
- Scores rise with more examples and level off after about 20.
- Plain examples beat chain-of-thought prompting.
- Temperature 0.

Caveat for all three ABSA papers: they score against fixed benchmark labels with exact matching. This project discovers its own aspects, which they do not measure, so their numbers transfer only partly.

**Not read yet:** *Do we still need Human Annotators? Prompting Large Language Models for Aspect Sentiment Quad Prediction* (2025, [arXiv:2502.13044](https://arxiv.org/abs/2502.13044)). Seen only as a search summary; not used as evidence.

## Prompting and structured output

**OpenAI: Prompt engineering guide.** [developers.openai.com](https://developers.openai.com/api/docs/guides/prompt-engineering) · Read: docs (search summary)
- Instructions in the system message, exact output format, examples as input/output pairs.

**OpenAI Help: Best practices for prompt engineering.** [help.openai.com](https://help.openai.com/en/articles/6654000-best-practices-for-prompt-engineering-with-the-openai-api) · Read: docs (search summary)
- Order: zero-shot, then few-shot, then fine-tuning only if neither works.

**Groq: Structured outputs.** [console.groq.com](https://console.groq.com/docs/structured-outputs) · Read: docs (search summary)
- `json_object` mode is used now; `json_schema` with `strict: true` is listed for `openai/gpt-oss-120b`. Community reports of it being ignored or failing ([thread](https://community.groq.com/t/structured-outputs-ignored-by-openai-gpt-oss-120b/687)) are why outputs are still validated in code.

## Rewriting opinions to stand alone

**Decontextualization: Making Sentences Stand-Alone**
Eunsol Choi, Jennimaria Palomaki, Matthew Lamm, Tom Kwiatkowski, Dipanjan Das, Michael Collins. TACL 9 (2021), pp. 447–461. [aclanthology.org/2021.tacl-1.27](https://aclanthology.org/2021.tacl-1.27) · Read: abstract (search summary)
- Rewrite a sentence, using its surrounding text, so it can be understood with no context and keeps the same meaning.
- Used here for the "opinion" sentence: it must carry the context from the rest of the review that it needs (what it is about, and why), not only replace pronouns.

**Dense X Retrieval: What Retrieval Granularity Should We Use?**
Tong Chen, Hongwei Wang, Sihao Chen, Wenhao Yu, Kaixin Ma, Xinran Zhao, Hongming Zhang, Dong Yu. EMNLP 2024, pp. 15159–15177. [aclanthology.org/2024.emnlp-main.845](https://aclanthology.org/2024.emnlp-main.845) · Read: abstract (search summary)
- Propositions: minimal, self-contained units of meaning that include the context needed to read them (for example resolved pronouns).
- Indexing by propositions beat indexing by passages for retrieval, and the retrieved text carried less irrelevant content.
- Supports storing each opinion as a self-contained sentence with only the quote it comes from, for RAG later.

**Anthropic: Introducing Contextual Retrieval** (Sept 2024). [anthropic.com/news/contextual-retrieval](https://www.anthropic.com/news/contextual-retrieval) · Read: blog (search summary)
- Add short chunk-specific context, written by an LLM from the whole document, to each chunk before indexing.
- Reported: top-20 retrieval failures down 49% (contextual embeddings + contextual BM25), 67% with reranking. A later independent study reports smaller gains, so treat the numbers as the vendor's own.

## Search (RAG)

**Reciprocal Rank Fusion outperforms Condorcet and Individual Rank Learning Methods**
Gordon V. Cormack, Charles L. A. Clarke, Stefan Büttcher. SIGIR 2009. [doi:10.1145/1571941.1572114](https://doi.org/10.1145/1571941.1572114) · Read: not read
- The merge rule of hybrid search (step 3 in notebook 08): each result gets 1 / (k + rank) from every list it is in, and the parts are added.
- k = 60 is the constant from this paper. Only ranks are used, so scores on different scales (BM25 and cosine) need no rescaling.

**all-MiniLM-L6-v2** (sentence-transformers model card). [huggingface.co/sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · Read: docs
- The embedding model for the opinion vectors (notebook 06) and the question in vector search (notebook 08): 384 numbers per sentence, English.

**BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation**
Jianlv Chen et al. 2024. [arXiv:2402.03216](https://arxiv.org/abs/2402.03216) · Read: not read
- A larger embedding model to compare with all-MiniLM-L6-v2 once the RAG test questions exist; the one that finds more right opinions is kept.

**bge-reranker-v2-m3** (BAAI model card). [huggingface.co/BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) · Read: docs
- The reranker of step 4 in notebook 08: it reads the question and one opinion together and scores how well the opinion answers it.
  Chosen over the smaller `cross-encoder/ms-marco-MiniLM-L6-v2`, which still ranked a nice cashier 1st for "rude cashier" (notebook 08).

**Elasticsearch documentation: dense_vector, kNN search, BM25 similarity.** [dense_vector](https://www.elastic.co/docs/reference/elasticsearch/mapping-reference/dense-vector) · [kNN search](https://www.elastic.co/docs/solutions/search/vector/knn) · Read: docs
- The search engine for steps 1 and 2 of RAG (notebook 08, `src/kfc_absa/elastic.py`): BM25 over the opinion and its quotes with the English analyzer, and an HNSW index on the stored vectors, with filters inside the kNN request.
- Vectors are kept as full floats (index type `hnsw`), not compressed, because the index is small. Elasticsearch's built-in RRF needs a paid license, so the merge stays in our own code (step 3).
- Step 5 (filters, `src/kfc_absa/search_filters.py`): keyword search puts the filter in a bool query's `filter`; vector search puts it in the kNN request's `filter`, so the graph walk only returns opinions that pass (the kNN search page, "filtered kNN search").

**The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries**
Jaime Carbonell, Jade Goldstein. SIGIR 1998. [doi:10.1145/290941.291025](https://doi.org/10.1145/290941.291025) · Read: not read
- Step 4b in notebook 08: pick results one by one, each scored as λ · relevance − (1 − λ) · highest similarity to the results already picked.
- Our relevance is the reranker's score, stretched per question to 0-1 (our own choice, because its range changed from 0.12 to 0.97 across questions), and the similarity is the cosine of the stored opinion vectors. Off until the RAG test questions decide.

## Saying "not found" when the search finds nothing useful (planned)

The search always returns its top k, even for a question the reviews cannot answer ("What is the capital of Finland?"). Real systems
handle this in up to three layers: a minimum reranker score, a separate "is this enough to answer?" check, and the answering model's own
"not found". The plan here: a minimum score chosen on the RAG test questions, plus the answer rule that already exists; the second
layer only if the tests show a need. The test questions must include questions with no answer in the reviews.

**Kapa.ai: How we prune RAG context.** [kapa.ai](https://www.kapa.ai/blog/how-we-prune-rag-context) · Read: search summary
- A score threshold is "the main dial between compression and recall". They keep the top few results whatever their score, as a guard
  against grading mistakes.

**Re-ranking for RAG.** [bthek1.github.io](https://bthek1.github.io/DL_methods/LLM/RAG/re-ranking.html) · Read: search summary
- Reranker scores rank results; they do not measure relevance on a fixed scale. bge-reranker gives raw scores, so any minimum must be
  tuned on labelled data.

**Microsoft: Semantic ranking in Azure AI Search.** [learn.microsoft.com](https://learn.microsoft.com/azure/search/semantic-ranking) · Read: search summary
- A reranker score from 0 to 4 per result, and a minimum can be set. No recommended value is given.

**SAGE: A Framework of Precise Retrieval for RAG.** [arXiv:2503.01713](https://arxiv.org/pdf/2503.01713) · Read: search summary
- Another way to cut: scores often drop sharply and then flatten; keep the results before the sharp drop.

**Corrective Retrieval Augmented Generation (CRAG)**
Shi-Qi Yan et al. 2024. [arXiv:2401.15884](https://arxiv.org/abs/2401.15884) · Read: search summary
- A small evaluator grades the found texts as correct (use them), incorrect (throw them away) or ambiguous, using two score limits.

**Sufficient Context: A New Lens on Retrieval Augmented Generation Systems**
Hailey Joren et al. (Google). ICLR 2025. [arXiv:2411.06037](https://arxiv.org/abs/2411.06037) · Read: search summary
- A prompted model decides whether the found texts are enough to answer; it agreed with people at least 93% of the time. Models given
  too little context tend to make up an answer rather than abstain.

**Benchmarking Large Language Models in Retrieval-Augmented Generation (RGB)**
Jiawei Chen et al. AAAI 2024. [arXiv:2309.01431](https://arxiv.org/abs/2309.01431) · Read: search summary
- One of its four tests is "negative rejection": only unhelpful texts are given, and the model should say the information is missing.
  Models struggled with it. This is why our test questions include questions with no answer.

## Test questions that look like real users

The system has no users yet, so there are no real questions to test on. The third test set is written by a model from a third
company (DeepSeek), which never sees the reviews, from instructions built on the sources below: six kinds of askers (restaurant
manager, regional manager, marketing, a possible customer, a quality manager, a staff trainer), CRAG's question types, and different
ways of writing (keywords only, lower case, Finnish, requests). Notebook 09, section 11; `rag_eval.QUESTION_WRITER_SYSTEM`.

**Ragas: synthetic test set generation with personas.** [docs.ragas.io](https://docs.ragas.io/en/stable/howtos/customizations/testgenerator/_persona_generator/) · Read: docs (search summary)
- Each test question is made from a persona (who asks, and why), a style and a length, so the questions are varied and sound like
  real users. Taken: personas and styles, and a model writing the questions. Not taken: giving the model the documents; ours never
  sees the reviews, so it writes what people want to know, not what the reviews happen to say.

**CRAG: Comprehensive RAG Benchmark**
Xiao Yang et al. NeurIPS 2024 Datasets and Benchmarks. [arXiv:2406.04744](https://arxiv.org/abs/2406.04744) · Read: search summary
- Eight question types: simple, simple with a condition, set, comparison, aggregation, multi-hop, post-processing, and false premise
  (a question built on something untrue, where the right answer is to say so). Taken: the question kinds in the question writer's
  instructions (simple, with a condition, list, comparison, counting or ranking, conclusion, false premise, outside the reviews).

**SubjQA: A Dataset for Subjectivity and Review Comprehension**
Johannes Bjerva et al. EMNLP 2020. [ACL Anthology](https://aclanthology.org/2020.emnlp-main.442) · Read: search summary
- Questions over reviews in six areas, restaurants among them; 73% of the questions are subjective (they ask for opinions, not
  facts), and systems built for factual questions do worse on them. Taken: most questions should ask what customers think or experienced.

**Practitioner guides on restaurant reviews.** [SpotOn](https://www.spoton.com/gated-assets/using-online-reviews-to-drive-operational-improvements),
[Typsy](https://blog.typsy.com/use-the-voice-of-the-customer-how-to-improve-operations-at-your-restaurant),
[Bar & Restaurant](https://www.barandrestaurant.com/ahf-50/turning-customer-reviews-operational-results),
[Flipdish](https://www.flipdish.com/resources/blog/google-reviews-free-menu-consultant) · Read: search summary (vendor blogs, not research)
- What managers look for in reviews: recurring complaints, staff who need training, speed, order accuracy, friendliness and
  cleanliness, and the root cause behind a complaint. Taken: what the manager and the staff trainer want to know, in the question writer's instructions.

## Question handling before search (planned)

The planned order, a design choice of this project and not taken from one source: (1) rewrite the question so it stands alone, (2) one planner call splits it into parts and marks each part SQL or RAG, (3) rewrite only the RAG parts into review-style words for search. The sources below agree that all three happen before search but disagree on the order of rewriting and routing.

**Retrieval-Augmented Generation for Large Language Models: A Survey**
Yunfan Gao et al. 2023. [arXiv:2312.10997](https://arxiv.org/abs/2312.10997) · Read: search summary
- Query rewriting is a pre-retrieval step. Routing is its own module that picks the data source for a query.

**A survey of query optimization for RAG.** [arXiv:2412.17558](https://arxiv.org/abs/2412.17558) · Read: search summary
- Four query operations: expansion, decomposition, disambiguation, abstraction. Decomposition splits a complex question into simpler sub-questions.

**Build an Advanced RAG Application (From Scratch)**, chapter 7 (Manning, preview). [manning.com](https://www.manning.com/preview/build-an-advanced-rag-application-from-scratch/chapter-7) · Read: search summary
- Order there: cache check, time filter, LLM routing, rewriting, optional decomposition, then search. Routing comes before rewriting.

**DoTA-RAG: Dynamic of Thought Aggregation RAG.** [arXiv:2506.12571](https://arxiv.org/abs/2506.12571) · Read: search summary
- The opposite order: rewrite noisy or misspelled queries first, then route to sub-indexes.

**A Library of LLM Intrinsics for Retrieval-Augmented Generation** (IBM). [arXiv:2504.11704](https://arxiv.org/abs/2504.11704) · Read: search summary
- A query-rewrite model turns the last chat turn into a standalone question, skips it when the turn is already clear, and is also meant for questions sent to databases or tools. Basis for step (1) going first.

**Dissecting Agentic RAG: A Component Ablation for Multi-Hop QA with a Local 7B Model.** [arXiv:2606.21553](https://arxiv.org/abs/2606.21553) · Read: search summary
- The question is split once at the start; the parts then run in order, each using what earlier parts found. Basis for passing SQL results (review ids) on to the RAG part.

### The router (built in `router.py`, notebook 11)

The design (question type opinions / numbers / both / neither; SQL can back up an opinions answer) is the author's. The sources show that a model picking the path per question is a standard part.

**LlamaIndex: router query engine and SQL router query engine.** [developers.llamaindex.ai](https://developers.llamaindex.ai/python/examples/query_engine/SQLRouterQueryEngine/) · Read: search summary
- A model reads a short description of each path (a SQL engine, a vector index) and picks one; a multi selector can send one question to several paths. Basis for describing each path's strengths in the router prompt and for the "both" route.

**Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity.** Soyeong Jeong et al., NAACL 2024. [arXiv:2403.14403](https://arxiv.org/abs/2403.14403) · Read: search summary
- A small classifier sorts each question before retrieval (no retrieval, one step, many steps). Shows that sorting questions first and sending each to a different path is a studied method. Not copied: our routes are about the kind of answer (counts, opinions), not the number of steps.

### Filters set by the model (built in `planner.py`, notebook 10)

**LangChain: self-query retriever.** [python.langchain.com](https://python.langchain.com/docs/how_to/self_query) · Read: search summary
- A model turns the question into a structured query: a search text plus filters on the stored fields, which the vector store then runs. The fields and their meaning are given to the model. Basis for reading the filter choices from the database and giving them to the planner.

**LlamaIndex: auto-retrieval from a vector database.** [developers.llamaindex.ai](https://developers.llamaindex.ai/python/framework/integrations/vector_stores/elasticsearch_auto_retriever/) · Read: search summary
- The model infers metadata filters and a query string from the question; either can be empty. The store is described to the model (what it holds, which filters it supports). Same idea; it supports letting a filter be empty when the question names none.

### The same question, the same filters (built in `cache.py`, notebook 10, section 11)

**Thinking Machines Lab (Horace He, 2025): Defeating Nondeterminism in LLM Inference.** [discussion with the link](https://community.openai.com/t/defeating-nondeterminism-in-llm-inference/1358623) · Read: search summary
- At temperature 0 the answer can still change, because the provider runs requests in batches of changing size and the sums come out slightly different. The fix is on the provider's side (batch-invariant kernels). Explains why our planner changed about 1 in 4 filters between runs.

**OpenAI cookbook: reproducible outputs with the seed parameter.** [developers.openai.com](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter) · Read: search summary
- A fixed seed makes outputs "mostly" the same, with no promise. OpenRouter lists `seed` for our model ([parameters](https://openrouter.ai/docs/api-reference/parameters)). Not used: a cache is sure.

**Majority vote over repeated runs for extraction (arXiv 2604.13502, SDOH extraction from clinical notes).** [arxiv.org](https://arxiv.org/pdf/2604.13502) · Read: search summary
- Asking three times and keeping the majority reduced run-to-run variation. Considered, not used: three times the cost, and the cache already gives the same filters.

**Redis: what is semantic caching.** [redis.io](https://redis.io/blog/what-is-semantic-caching/) · Read: search summary
- Caches for model replies are standard in production; a cache by meaning also matches reworded questions but can return a wrong answer when the threshold is loose. Basis for keeping our cache exact (same question text only).

**Fu Bang (2023): GPTCache: An Open-Source Semantic Cache for LLM Applications Enabling Faster Answers and Cost Savings.** NLP-OSS workshop, ACL 2023. [aclanthology.org](https://aclanthology.org/2023.nlposs-1.24/) · Read: not read, known by name
- A semantic cache: embed the question, find the closest saved one, reuse its answer above a similarity line. Named when the author asked about reusing answers for close questions (2026-12-24); our plan keys the cache on the planner's settings instead (docs/plan.md, "Later, maybe").


## Writing the answer from a SQL result (answer prompt v4, notebook 07, Part B)

Sending the query to the answer step was the author's call, after a rule alone (v2) did not stop sentences from dropping part of the question. The sources show that the question, the SQL and the result together is the usual input of this step.

**LangChain: Build a Question/Answering system over SQL data.** [python.langchain.com](https://python.langchain.com/docs/tutorials/sql_qa) · Read: search summary
- The answer prompt gets the user question, the SQL query and the SQL result. The tutorial also warns that running model-written SQL is risky and leaves the protection to the builder. Basis for sending the query; our checks (one read-only SELECT, known tables, row and time limits) are that protection.

**LlamaIndex: Workflows for Advanced Text-to-SQL.** [developers.llamaindex.ai](https://developers.llamaindex.ai/python/examples/workflow/advanced_text_to_sql/) · Read: search summary
- The response step gets the question, the SQL and the SQL response. Same input as LangChain.

**CoSQL: A Conversational Text-to-SQL Challenge.** Tao Yu et al., EMNLP 2019. [arXiv:1909.05378](https://arxiv.org/abs/1909.05378) · Read: search summary
- Its response task gives the model the SQL and the result, and stresses that the sentence must stay consistent with the SQL. That is the problem v1 had (question 10 lost "1-star").

**Enhancing Accuracy and Maintainability in Nuclear Plant Data Retrieval: A Function-Calling LLM Approach Over NL-to-SQL.** [arXiv:2506.08757](https://arxiv.org/abs/2506.08757) · Read: search summary
- Faithfulness: every claim in the answer must be backed by the query output. Basis for the planned number check (every number in the sentence must be in the result or the question).

**CYCLESQL.** [arXiv:2411.02948](https://arxiv.org/abs/2411.02948) · Read: search summary
- A sentence written from the SQL can look right even when the SQL is wrong. Why the query rows are scored on their own (same rows as the correct SQL), not through the sentence.

## Counting opinions for percentages (in the semantic layer since 2026-12-22, notebook 07)

The rule, decided by the author: count each (review, aspect, sentiment) once. A review with 2 negative staff opinions counts as 1 negative; a review with 1 positive and 1 negative staff opinion counts as 1 positive and 1 negative. "% negative" for an aspect = negative counts / all counts of that aspect, so the parts add up to 100%. The sources below report per-topic sentiment and how often a topic comes up as two separate numbers; none of them states the once-per-review rule.

**Oracle Social: The Dashboards Tab.** [docs.oracle.com](https://docs.oracle.com/cloud/social/doc.1/srm/vitrue-analytics/listen-dashboards-tab.html) · Read: search summary
- Share of voice = each topic's share of all conversations. Sentiment = the negative / neutral / positive split inside each topic. Two separate views.

**Mentionlytics: Share of Voice dashboard.** [intercom.help/mentionlytics](https://intercom.help/mentionlytics/en/articles/985265-share-of-voice-sov-dashboard) · Read: search summary
- One view switches between share of mentions and share of sentiment (positive, negative, neutral).

**Texta: Sentiment dashboard.** [texta.ai](https://www.texta.ai/blog/sentiment-dashboard) · Read: search summary
- Topic tables should show the mention count next to the sentiment split, and low-volume topics need care. Basis for always showing the count beside the %.

## Asking back when a question is unclear (planned)

The rule, decided by the author: no silent defaults. When something in a question is open (for example, "complained about staff" could mean any complaint or mostly complaints), the planner asks the user first and runs only after the answer. Clear questions run directly.

**Asking Clarifying Questions in Open-Domain Information-Seeking Conversations**
Mohammad Aliannejadi, Hamed Zamani, Fabio Crestani, W. Bruce Croft. SIGIR 2019, pp. 475–484. [doi:10.1145/3331184.3331265](https://doi.org/10.1145/3331184.3331265) · [arXiv:1907.06554](https://arxiv.org/abs/1907.06554) · Read: search summary
- A search system asks the user a clarifying question when the request is unclear, then searches with the answer.
- In their tests with an ideal question picked by hand, one good clarifying question raised top-1 precision (P@1) by over 170%. That is an upper bound, not what a real system gets.

**ConvAI3: Generating Clarifying Questions for Open-Domain Dialogue Systems (ClariQ)**
Mohammad Aliannejadi, Julia Kiseleva, Aleksandr Chuklin, Jeff Dalton, Mikhail Burtsev. 2020. [arXiv:2009.11352](https://arxiv.org/abs/2009.11352) · [GitHub](https://github.com/aliannejadi/ClariQ) · Read: search summary
- A dataset built on Qulac (above). Each request has a "clarification need" label from 1 (clear, no question back needed) to 4. Predicting this label is one of the challenge's tasks.
- Used here as support for the author's clarity classifier (notebook 13, 2026-12-23): deciding whether a question needs a question back is a known classification task. Its data is not used: the requests are general web searches, it has no "not in the reviews" label, and its license is listed as unknown.

## Splitting messages and asking back (the decomposer, notebook 12; researched 2026-12-23)

The design is the author's: never assume what users type. These sources back parts of it.

**DialogUSR: Complex Dialogue Utterance Splitting and Reformulation for Multiple Intent Detection**
Haoran Meng et al. Findings of EMNLP 2022. [aclanthology.org/2022.findings-emnlp.234](https://aclanthology.org/2022.findings-emnlp.234) · [arXiv:2210.11279](https://arxiv.org/abs/2210.11279) · Read: search summary
- Splits a message with several intents into single-intent sub-queries, then restores the words each sub-query left out or pointed to ("it", "that"). A plug-in step before an existing chatbot. Basis for the decomposer's split-then-rewrite.

**Do Large Language Model Understand Multi-Intent Spoken Language?** [arXiv:2403.04481](https://arxiv.org/abs/2403.04481) · Read: search summary
- With prompting, LLMs match or beat trained multi-intent models; also a divide-solve-combine prompting method (AAAI). Basis for using a prompted model, not a trained one.

**HiFi-RAG: Hierarchical Content Filtering and Two-Pass Generation for Open-Domain RAG** [arXiv:2512.22442](https://arxiv.org/abs/2512.22442) · Read: search summary
- User queries are often too long or chatty for search; a model first pulls out the core intent as concise queries. Basis for rewriting long, many-sentence messages into short parts.

**Manning, AI Agents and Applications, chapter 9** [manning.com](https://www.manning.com/preview/ai-agents-and-applications/chapter-9) · Read: search summary
- Search with the rewritten question, but keep the original question for writing the answer. Basis for keeping the user's message next to its parts.

**CLAM: Selective Clarification for Ambiguous Questions** Lorenz Kuhn et al. [arXiv:2212.07769](https://arxiv.org/abs/2212.07769) · Read: search summary
- Answer clear questions directly; ask a follow-up only when the question is ambiguous.

**Clarify When Necessary: Resolving Ambiguity Through Interaction with LMs** [arXiv:2311.09469](https://arxiv.org/abs/2311.09469) · Read: search summary
- Three steps: decide when to ask, decide what to ask, and use the user's reply.

**ClarifyMT-Bench** [arXiv:2512.21120](https://arxiv.org/abs/2512.21120) · and **Clarify, Abstain or Answer?** (INLG 2026) [arXiv:2605.25831](https://arxiv.org/abs/2605.25831) · Read: search summary
- Most models answer too early instead of asking, more so deeper in a chat; by default they rarely ask back. The second paper found no published work that mixes answering, asking back and declining in one reply. So "answer the clear parts, ask about the unclear part" is the author's own design, and must be tested here.

**A Small Model Asks Better: Fine-Tuning Query Clarification for RAG** [arXiv:2610.28686](https://arxiv.org/abs/2610.28686) · Read: search summary
- Prompted models ask back too often or too rarely. Basis for scoring both mistakes separately in the test.

**LangGraph: interrupts and human-in-the-loop** [docs.langchain.com](https://docs.langchain.com/oss/python/langgraph/interrupts) · Read: search summary
- `interrupt()` pauses the flow and saves its state; the user's reply resumes it (`Command(resume=...)`). Needs a checkpointer (saved state) and a thread id (which chat). Basis for asking back and remembering the reply.

**Unsupervised Question Clarity Prediction Through Retrieved Item Coherency**
Negar Arabzadeh, Mahsa Seifikar, Charles L. A. Clarke. CIKM 2022. [arXiv:2208.04882](https://arxiv.org/abs/2208.04882) · Read: search summary
- A clear question finds passages that agree with each other; an unclear question finds scattered ones. They measure how connected the found passages are and use it to decide whether to ask back, with no training data. Supports the author's own idea (2026-12-23): search first, and ask back when the matching reviews are weak or scattered.

**AWS: Improve LLM responses in RAG use cases by interacting with the user** [aws.amazon.com](https://aws.amazon.com/blogs/machine-learning/improve-llm-responses-in-rag-use-cases-by-interacting-with-the-user) · Read: search summary
- A LangChain agent gets an "ask the human" tool next to its search tool, for vague questions.

**Efficient Few-Shot Learning Without Prompts (SetFit)**
Lewis Tunstall, Nils Reimers, Unso Eun Seo Jo, Luke Bates, Daniel Korat, Moshe Wasserblat, Oren Pereg. 2022.
[arXiv:2209.11055](https://arxiv.org/abs/2209.11055) · and the SetFit guide [huggingface.co/docs/setfit](https://huggingface.co/docs/setfit/conceptual_guides/setfit) · Read: abstract and guide
- Fine-tunes a sentence embedding model on pairs of labelled texts (same label: pulled together; different labels: pushed apart),
  then trains a logistic regression on the new vectors. Made for few labelled examples. By default every pair is used, with the
  smaller pair type repeated so both types are equal ("oversampling"). Basis for the next clarity classifier try (notebook 13):
  the fixed BGE-M3 vector did not catch the one word that makes a question vague.

**Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks**
Nils Reimers, Iryna Gurevych. EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084) · Read: known, not re-read
- Trains a model on sentence pairs so that one vector per sentence can be compared by cosine similarity. The base of the
  sentence-transformers library used here, and of SetFit's pair training.

**Scikit-learn: Machine Learning in Python**
Fabian Pedregosa et al. JMLR 12, 2011. [jmlr.org](https://jmlr.org/papers/v12/pedregosa11a.html) · Read: library docs
- The three clarity classifiers (logistic regression, random forest, gradient boosting), the stratified split, GridSearchCV and
  the scores (notebook 13, sections 11-12).

**Annotation Artifacts in Natural Language Inference Data**
Suchin Gururangan et al. NAACL 2018. [arXiv:1803.02324](https://arxiv.org/abs/1803.02324) · Read: known, not re-read
- Texts written to order carry traces of how they were written (word choice, length), and a model can learn those traces instead of
  the task. Matches what notebook 13 found: DeepSeek wrote short vague and long clear questions, and the first classifier learned length.

**Shortcut Learning in Deep Neural Networks**
Robert Geirhos et al. Nature Machine Intelligence, 2020. [arXiv:2004.07780](https://arxiv.org/abs/2004.07780) · Read: known, not re-read
- A model takes the easiest pattern that fits the training data, and a test from the same source does not show it; a test from
  another source does. Basis for checking the classifier on the 20 questions the author labelled first (from DeepSeek's first run, another prompt), not only on the test half.

**LoRA: Low-Rank Adaptation of Large Language Models**
Edward J. Hu et al. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685) · Read: known, not re-read
- Keeps a model's own numbers frozen and trains two small matrices beside chosen weight matrices; their product is added to the
  frozen output. Applied to the attention's query and value matrices in the paper. Results close to training every number, with no
  extra time when the model is used. Basis for training BGE-M3 on the laptop's 8 GB graphics card (notebook 13, section 14).

**PEFT: Parameter-Efficient Fine-Tuning library** (Hugging Face) [github.com/huggingface/peft](https://github.com/huggingface/peft) · Read: used
- The library that adds the LoRA numbers to BGE-M3 (`LoraConfig`), used through sentence-transformers' `add_adapter`.

**Other kinds of parameter-efficient fine-tuning (for the choice of LoRA)** · Read: known, not re-read
- Adapters: Houlsby et al. 2019, [arXiv:1902.00751](https://arxiv.org/abs/1902.00751): small new layers between the model's
  layers; they add time every time the model runs.
- Prompt tuning: Lester et al. 2021, [arXiv:2104.08691](https://arxiv.org/abs/2104.08691): learned "words" before every input;
  it matches full training only on very large models.
- BitFit: Ben Zaken et al. 2021, [arXiv:2106.10199](https://arxiv.org/abs/2106.10199): trains only the bias numbers.
- QLoRA: Dettmers et al. 2023, [arXiv:2305.14314](https://arxiv.org/abs/2305.14314): LoRA on a model stored in 4 bits, for
  models that do not fit in memory even when frozen. Not needed here: BGE-M3 fits.

**Distilling the Knowledge in a Neural Network**
Geoffrey Hinton, Oriol Vinyals, Jeff Dean. 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) · Read: known, not re-read
- A small "student" model is trained on the outputs of a large "teacher". Basis for the author's later idea: a teacher model
  teaches a small model to be the decomposer and the ask-back step (plan.md). See also "A Small Model Asks Better" above.


**Self-Consistency Improves Chain of Thought Reasoning in Language Models**
Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc Le, Ed Chi, Sharan Narang, Aakanksha Chowdhery, Denny Zhou. ICLR 2023.
[arXiv:2203.11171](https://arxiv.org/abs/2203.11171) · Read: known, not re-read
- Ask the model several times and take the answer most runs give. The paper votes over reasoning paths for maths answers; the
  rewrite check uses the same idea for a yes/no verdict: 3 runs at once, the majority decides (notebook 12, section 25). Our own
  measure came first: two runs of the same check prompt shared only about half their flags.
