# Agentic RAG Pipeline for Q&A

Ask a question and get an answer drawn from Wikipedia, with links to the articles used.

## How it works

1. Searches Wikipedia for a topic and downloads the article text, with timeouts and retries.
2. Splits the text into chunks (900 characters, 120 overlap) and embeds them with `all-MiniLM-L6-v2`.
3. Drops near-duplicate chunks (cosine similarity of 0.85 or higher).
4. Indexes the rest in Chroma and retrieves 4 chunks with maximal marginal relevance (MMR), which trades some relevance for variety.
5. Sends those chunks to Llama 3.1 8B Instruct, which is told to answer only from that context.

## App and notebook

| | `app.py` (Streamlit) | `rag_pipeline.ipynb` |
|---|---|---|
| Wikipedia retrieval and answers | Yes | Yes |
| Links to sources | Yes | No |
| LLM router that decides whether to retrieve | No | Yes |
| Conversation history | No | Yes |
| PDF loading | No | Yes |

## Run it

You need a [Hugging Face token](https://huggingface.co/settings/tokens).

```bash
git clone https://github.com/amanpreet60/llm_agentic_rag_system.git
cd llm_agentic_rag_system
pip install -r requirements.txt
export HF_TOKEN=your_token
streamlit run app.py
```

## Limitations

- The Chroma index is in memory, so it is rebuilt each time the app restarts.
- The notebook's faithfulness score only checks word overlap with the retrieved text. It is a rough check, not a real evaluation.
