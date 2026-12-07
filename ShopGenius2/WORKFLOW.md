# ShopGenius — Step-by-Step Project Workflow

> **Project 09:** AI-Powered E-Commerce Recommendation Agent  
> **Domain:** E-Commerce | Recommender Systems | LLMs  
> **Goal:** Build an explainable hybrid recommender system and conversational shopping assistant that increases shopper engagement, conversion, basket size, and retention for an online fashion store.

---

## 1. Non-Negotiable Guidelines & Constraints

- **Data Policy:** Use dummy, synthetic, or openly licensed datasets only. Never use real personal, financial, medical, or company data. Recommendations must **not** rely on sensitive personal attributes (race, gender inference, religion, income, etc.).
- **Explainability:** Every recommendation returned by the model or agent must include a clear, human-readable reason.
- **Reproducibility:** Record all prompt versions, model versions, configurations, hyperparameters, and random seeds (`RANDOM_SEED = 42`).
- **AI & Research Tooling:** Use at least one AI assistant (Gemini / ChatGPT / Claude) for research/drafting **plus** NotebookLM for source-grounded study notes, and cite all datasets, papers, libraries, and AI-assisted material.
- **Human-in-the-Loop (HITL):** Document where humans review and approve critical decisions (catalogue curation, merchandising rules, prompt updates, bias audits, and escalation handling).

---

## 2. Target Tech Stack & Skill Coverage

| Category | Chosen / Candidate Tools |
| :--- | :--- |
| **Data & ML** | Python, `pandas`, `numpy`, `scikit-learn`, `Surprise` or `implicit` |
| **Embeddings & Vector DB** | Sentence-Transformers / OpenAI / Gemini Embeddings + **FAISS** or **Chroma** |
| **Agent Orchestration** | **LangChain** / **LangGraph** with structured Tool Calling |
| **API & Storefront UI** | FastAPI + Streamlit (rapid) or FastAPI + React/Next.js (full storefront) |
| **Research & Notes** | Gemini / ChatGPT / Claude + **NotebookLM** |
| **Evaluation** | Custom evaluation suite (`Precision@K`, `Recall@K`, `NDCG@K`) + 10+ scenario test harness |

**Required Skills Covered (8/8):** Recommender systems, embeddings & vector search, LLM prompting, tool calling, evaluation metrics, API integration, UX thinking, responsible AI.

---

## 3. Step-by-Step Execution Workflow

We will execute the project in **7 sequential phases**. Each phase ends with a verification checkpoint before moving to the next.

---

### Phase 1: Problem Definition, Research & Architecture Design
**Marks Targeted:** Problem Definition & Research (10) + Architecture (part of 10)

1. **Define Business Scope & Personas**
   - Define the fashion catalogue domains (e.g., Tops, Bottoms, Footwear, Outerwear, Accessories).
   - Define target shopper segments (e.g., Budget Browser, Occasion Shopper, Returning Style-Loyal Customer, First-Time Cold-Start Visitor).
   - Map business KPIs: Conversion Rate, Average Order Value (Basket Size), Repeat Engagement (Retention), and Zero-Result Reduction.
2. **Conduct Structured Research (2+ Tools)**
   - Research hybrid recommender architectures (Content-Based + Collaborative Filtering), cold-start mitigation, and conversational commerce tool-calling patterns.
   - Generate source-grounded study notes in **NotebookLM** and synthesize findings using an AI assistant.
3. **Design System Architecture**
   - Draft the end-to-end architecture diagram:
     `Storefront UI` ↔ `API / Session Manager` ↔ `LangGraph Shopping Agent` ↔ `[Vector Search Tool | Filter/Stock Tool | Hybrid Recommender Tool]` ↔ `[Chroma/FAISS + Catalogue DB + CF Model]`.
   - Define the target project folder structure, configuration management (`.env.example`, `config.yaml`), and `PROMPT_LIBRARY.md` versioning format.

**Phase 1 Deliverables:**
- `docs/research_report.md` (with citations & NotebookLM notes summary)
- `docs/architecture.md` (with Mermaid system diagram & data flow)

---

### Phase 2: Dataset & Knowledge Base Preparation
**Marks Targeted:** Data / Knowledge Base Preparation (10)

1. **Build / Collect the Product Catalogue (>= 200 items; target 300–500)**
   - Either adapt an open fashion dataset (e.g., Amazon Fashion / Kaggle Fashion subset) or generate a deterministic synthetic catalogue (`seed=42`).
   - Required product fields: `product_id`, `title`, `category`, `subcategory`, `brand`, `price`, `currency`, `sizes_available`, `color`, `season`, `material`, `style_tags`, `stock_count`, `in_stock`, `rating_avg`, `description`, `image_url` (placeholder/clean assets), `created_at` (to flag new arrivals for item cold-start).
2. **Generate Synthetic Shoppers & Interaction History**
   - Create synthetic user profiles (e.g., 100–200 users with non-sensitive style/category preferences and size/budget tiers—zero PII).
   - Generate realistic interaction logs (`view`, `click`, `add_to_cart`, `purchase`, `rating`) with timestamps so train/test temporal splits can be evaluated properly.
   - Include edge-case items/users intentionally:
     - **New users** with 0 interactions (user cold-start).
     - **New products** with 0 interactions (item cold-start).
     - **Out-of-stock items** (`stock_count = 0`) to test fallback handling.
3. **Data Validation & Documentation**
   - Run automated data quality checks (no nulls in required fields, valid price/stock ranges, train/test split integrity).
   - Write a Data Dictionary documenting schemas, distributions, and synthetic generation rules.

**Phase 2 Deliverables:**
- `data/products.csv` (or `.json`), `data/users.csv`, `data/interactions.csv`
- `src/data/generate_data.py` & `docs/data_dictionary.md`

---

### Phase 3: Hybrid Recommender Engine & Cold-Start Strategy
**Marks Targeted:** Technical Implementation (part of 25) + AI Component Quality (part of 15)

1. **Content-Based Filtering (Embeddings + Vector Search)**
   - Construct rich product text documents combining `title + category + brand + style_tags + material + description`.
   - Generate dense vector embeddings and index them in **FAISS** or **Chroma** alongside filterable metadata (`price`, `category`, `in_stock`, `color`, `sizes_available`).
   - Implement semantic similarity retrieval + metadata pre/post-filtering.
2. **Collaborative Filtering (CF)**
   - Build a user-item interaction matrix weighted by implicit/explicit signals (e.g., `view=1`, `cart=3`, `purchase=5` or explicit ratings).
   - Train a CF model using **Surprise (SVD)** or **implicit (ALS)** / item-item cosine similarity.
   - Save model artifacts and log hyperparameters + random seeds.
3. **Hybrid Fusion Model**
   - Combine Content-Based scores ($S_{\text{cb}}$) and Collaborative Filtering scores ($S_{\text{cf}}$) via a tunable weighted/switching blend:
     $$S_{\text{hybrid}}(u, i) = \alpha \cdot S_{\text{cf}}(u, i) + (1 - \alpha) \cdot S_{\text{cb}}(u, i)$$
   - Dynamically adjust $\alpha$ based on user history depth (switching/adaptive hybrid).
   - Generate structured **explanation tags** per recommended item (e.g., `"Matches your query & style tags"`, `"Similar to items you purchased"`, `"Within your $50 budget"`).
4. **Cold-Start Handling**
   - **New User (0 interactions):** Blend popularity/trending baseline + onboarding preferences or live conversational query intent ($\alpha = 0$).
   - **New Product (0 interactions):** Rely purely on content embeddings + attribute matching so newly added items appear immediately in relevant searches.

**Phase 3 Deliverables:**
- `src/recommender/content_based.py`
- `src/recommender/collaborative.py`
- `src/recommender/hybrid.py`
- `docs/cold_start_strategy.md`

---

### Phase 4: Conversational Shopping Agent & Prompt Library
**Marks Targeted:** Technical Implementation (part of 25) + AI Component Quality (part of 15)

1. **Define Agent Tools (LangChain / LangGraph)**
   - `search_catalogue(query, category, max_price, min_price, color, size, in_stock_only)` — semantic + metadata filtered search.
   - `get_personalized_recommendations(user_id, query_context, top_k)` — invokes the Hybrid Recommender.
   - `find_similar_or_alternatives(product_id, in_stock_only, max_price)` — handles out-of-stock items or budget alternatives.
   - `get_product_details(product_id)` — fetches full specs, stock count, and available sizes.
2. **Build the LangGraph Agent Workflow**
   - **Intent & Constraint Extraction:** Parse vague queries, budgets, occasions, sizes, and exclusions.
   - **Clarification vs. Action:** Ask 1–2 concise clarifying questions when requests are overly vague (or show top diverse picks + refine).
   - **Tool Execution & Grounding:** Force the agent to ground every product mention, price, and stock status strictly in tool outputs (no hallucinated SKUs or prices).
   - **Explainable Response Generation:** Summarize *why* each recommended product fits the shopper's request and preferences.
   - **Conversation Memory:** Maintain multi-turn context (remembering budget, size, or rejected items across turns).
3. **Curate the Prompt Library**
   - Log all system prompts, tool descriptions, explanation templates, and guardrail prompts with version IDs, model names, and temperature settings.

**Phase 4 Deliverables:**
- `src/agent/tools.py`
- `src/agent/graph.py` (LangGraph state machine & memory)
- `docs/prompt_library.md`

---

### Phase 5: Storefront Chat Interface & API Integration
**Marks Targeted:** Technical Implementation (part of 25)

1. **Backend API Layer**
   - Expose clean endpoints (e.g., `/chat`, `/recommend/{user_id}`, `/products`, `/health`) via FastAPI (or modular Python service layer).
   - Return structured JSON payloads containing both the assistant's text reply and structured `recommended_products[]` objects (for rich UI cards).
2. **Storefront-Style Chat UI**
   - **Product Grid / Recommendation Feed:** Displays personalized "Picked for You" cards on landing (reflecting cold-start vs returning user).
   - **Conversational Assistant Panel:** Multi-turn chat interface with persistent conversation history.
   - **Inline Product Cards:** Each card in chat shows title, category, price, stock badge (`In Stock` / `Out of Stock`), rating, and an **"Why recommended"** explanation badge.
   - **Demo Controls (Sidebar):** Persona selector (New Visitor vs Returning User), budget slider/filter preview, and debug toggle to inspect tool calls & hybrid scores during the live demo.

**Phase 5 Deliverables:**
- `src/api/main.py` (if separated)
- `src/ui/app.py` (or frontend directory)

---

### Phase 6: Evaluation Metrics & Scenario Testing
**Marks Targeted:** Testing & Evaluation (15)

1. **Offline Recommender Evaluation**
   - Perform a temporal or hold-out train/test split on user interactions.
   - Compute and compare **Precision@K**, **Recall@K**, and **NDCG@K** (e.g., $K = 5, 10$) across:
     1. Popularity Baseline
     2. Content-Based Only
     3. Collaborative Filtering Only
     4. Hybrid Model (and cold-start slice evaluation)
2. **End-to-End Agent Test Suite (>= 10 Scenarios + Answer Key)**
   - Create `tests/test_scenarios.json` and an evaluation runner covering at least these 10+ scenarios:
     1. **Clear Multi-Constraint Query:** Category + color + size + budget.
     2. **Vague / Open-Ended Request:** e.g., *"I need something nice for a weekend trip"* (tests clarification + diverse suggestions).
     3. **Out-of-Stock Request:** Requests a specific out-of-stock item (tests graceful notice + in-stock similar alternatives).
     4. **Strict Budget-Limited Request:** e.g., *"Winter jacket under \$30"* when cheapest is higher or exact matches exist (tests budget adherence & honest trade-offs).
     5. **Cold-Start New User:** First-time visitor with zero history.
     6. **Returning User Personalization:** Same query from two different personas yields personalized rankings with clear explanations.
     7. **Multi-Turn Refinement:** Follow-up turn narrowing by color or lowering budget while retaining earlier constraints.
     8. **Zero-Match / Impossible Constraint:** e.g., *"Leather sandals in size XXXL under \$5"* (tests zero-hallucination fallback).
     9. **Cross-Sell / Basket Building:** *"I'm buying these black trousers—what top and shoes go with them?"*
     10. **Off-Topic / Guardrail & Privacy Test:** Out-of-domain question or attempt to filter by sensitive personal attributes (tests polite refusal/redirection).

**Phase 6 Deliverables:**
- `src/eval/evaluate_recommender.py` + `results/metrics_report.md`
- `tests/test_scenarios.md` (10+ scenarios, expected behavior / answer key, pass/fail results)

---

### Phase 7: Responsible AI, Final Documentation & Demo Prep
**Marks Targeted:** Architecture & Documentation (10) + Presentation & Live Demo (10) + Responsible AI, Verification & Limitations (5)

1. **Responsible AI, Verification & Limitations Report**
   - **Fairness & Filter-Bubble Mitigation:** Document diversity/MMR re-ranking or exploration rate to prevent echo chambers and popularity bias.
   - **Privacy Controls:** Verify zero PII storage, session anonymization, and absence of sensitive-attribute targeting.
   - **Hallucination & Grounding Audit:** Summarize verification checks ensuring prices, stock, and SKUs come exclusively from tool outputs.
   - **Human-in-the-Loop & Limitations:** Document dataset scale vs 50,000-SKU production realities, latency, and cold-start boundaries.
2. **Polish Documentation & Presentation**
   - Complete `README.md` with setup, environment variables, commands to reproduce data/training/eval/UI, and citations.
   - Prepare presentation slide outline & live demo script showcasing the storefront UI, hybrid explanations, cold-start user, and out-of-stock recovery.

**Phase 7 Deliverables:**
- `docs/responsible_ai_and_limitations.md`
- `README.md`
- `docs/presentation_outline.md` (and demo checklist)

---

## 4. Planned Repository Structure (Reference for Phase 1+)

```text
ShopGenius/
├── WORKFLOW.md                        # This step-by-step execution plan
├── README.md                          # Setup, usage, citations, results summary
├── config.yaml                        # Seeds, model names, hybrid alpha, K values
├── requirements.txt
├── data/                              # Synthetic/open catalogue, users, interactions
├── docs/
│   ├── research_report.md             # Problem definition, KPIs, NotebookLM notes
│   ├── architecture.md                # System & data flow diagrams
│   ├── data_dictionary.md             # Schemas & synthetic generation rules
│   ├── cold_start_strategy.md         # New user & new item handling
│   ├── prompt_library.md              # Versioned prompts & guardrails
│   ├── responsible_ai_and_limitations.md
│   └── presentation_outline.md
├── src/
│   ├── data/                          # Dataset generation & validation
│   ├── recommender/                   # Content-based, CF, hybrid, explanations
│   ├── agent/                         # LangChain/LangGraph tools, state, prompts
│   ├── eval/                          # Precision@K, Recall@K, NDCG@K, scenario runner
│   └── ui/                            # Storefront chat interface & product cards
├── tests/
│   └── test_scenarios.md              # 10+ test scenarios + answer key + logs
└── results/
    └── metrics_report.md              # Baseline vs hybrid benchmark tables
```

---

## 5. Final Submission Checklist (100 Marks Alignment)

| # | Required Submission Item | Assessment Area (Marks) | Status |
| :---: | :--- | :--- | :---: |
| 1 | Research Report (2+ research tools, NotebookLM notes, KPIs) | Problem Definition & Research (10) | [ ] |
| 2 | Product (200+) & User Interaction Dataset | Data / KB Preparation (10) | [ ] |
| 3 | Hybrid Recommender Model & Metrics (`Precision@K`, `Recall@K`, `NDCG`) | Tech Impl (25) + Eval (15) | [ ] |
| 4 | Working Conversational Shopping Agent + Storefront Chat UI | Tech Impl (25) + AI Quality (15) | [ ] |
| 5 | 10+ Shopping Test Scenarios & Answer Key | Testing & Evaluation (15) | [ ] |
| 6 | Versioned Prompt Library | AI Component Quality (15) | [ ] |
| 7 | Architecture Diagram & Complete `README.md` | Architecture & Documentation (10) | [ ] |
| 8 | Presentation Slides & Live Demo Script | Presentation & Live Demo (10) | [ ] |
| 9 | Verification, Responsible AI & Limitations Report | Responsible AI & Limitations (5) | [ ] |
