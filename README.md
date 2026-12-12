# Campus Mart Customer Support Assistant (HCCDA-AI Lab 2)

| | |
|---|---|
| **Name** | Umer Mahmood |
| **Roll Number** | YOUR ROLL NUMBER |
| **Class** | HCCDA-AI, Batch 02 |

## Project Overview
This project is an AI-powered customer support assistant designed for Campus Mart supermarket using LangChain. It helps customers get information about store policies, product availability, pricing, and payment options.

### Main Features

- **`search_policy` (RAG Tool):** Reads the `data/store_policy.txt` file, divides the content into 300-character chunks with 50-character overlap, and stores embeddings in an in-memory vector database. It retrieves the 3 most relevant results based on the customer's question.

- **`check_stock` (MCP Tool):** Uses the MCP server (`stock_server.py`) to check product information, including available sizes, stock status, quantity, and price in Pakistani Rupees.

- **AI Agent (`agent.py`):** Understands customer questions and decides whether to use the policy search tool, stock checking tool, both tools, or respond directly. If the requested information is unavailable, it responds with: *I don't know. Please ask at the customer counter.*

## Project Structure

```text
data/store_policy.txt   Store policy information used for RAG
stock_server.py         MCP server for checking product stock
agent.py                RAG implementation, AI agent and 5 test questions
screenshots/            Screenshots showing test results
```

## Installation and Execution

**Models Used:**
- Chat Model: `gemini-3.1-flash-lite`
- Embedding Model: `gemini-embedding-001`

Install the required Python packages:

```powershell
pip install "langchain[mcp]" langchain-text-splitters fastmcp langchain-google-genai python-dotenv numpy
```

Add your Gemini API key to the `.env` file:

```env
GOOGLE_API_KEY=your-key-here
```

Alternatively, set the API key directly in PowerShell:

```powershell
$env:GOOGLE_API_KEY = "your-key-here"
```

Run the project:

```powershell
python agent.py
```

## Test Cases and Expected Results

The following questions are used to verify the assistant's responses and tool selection.

| # | Customer Question | Expected Tool Usage |
|---|---|---|
| 1 | Can I return a biscuit packet after opening it? | `search_policy` |
| 2 | Do you have rice available, and how much does it cost? | `check_stock` |
| 3 | Will I get free home delivery on an order worth Rs. 2,500? | `search_policy` |
| 4 | Is milk available, and do you accept JazzCash payments? | `check_stock` + `search_policy` |
| 5 | Who owns Campus Mart? | No tool — fallback response |
