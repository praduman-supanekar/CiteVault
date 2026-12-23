# Zero-Budget Deployment
CiteVault runs with zero paid databases by storing chunks and embeddings inside SQLite. It can be hosted for free on Oracle Always Free VM, Render, or locally inside Android Termux.

# Supported AI Providers
CiteVault supports Google Gemini (gemini-2.5-flash), Groq (openai/gpt-oss-120b), local Ollama (llama3.2), and a deterministic offline extractive engine for zero-API CI testing.

# Security and Privacy
API keys are read only from environment variables (CITEVAULT_API_KEY and GEMINI_API_KEY) and are never written to SQLite or committed to version control.
