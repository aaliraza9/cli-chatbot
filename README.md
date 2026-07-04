# CLI Chatbot

A lightweight command-line chatbot built with Python and LangChain. It demonstrates conversational agents, memory, tool usage, prompt engineering, and a simple custom parsing pipeline.

## Features

- Interactive CLI chat experience
- Memory-aware conversational agent
- Built-in tools for:
  - summarizing text
  - inferring sentiment
  - expanding concepts
  - retrieving wiki-style information
- Custom command to transform text into uppercase output
- Evaluation script for testing the summarizer behavior

## Project Files

- chatbot.py: Main chatbot application and tool definitions
- eval_bot.py: Simple evaluation harness for testing generated summaries
- .env: Environment file for your OpenAI API key

## Requirements

- Python 3.10+
- An OpenAI API key

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   .\venv\Scripts\activate
   ```

2. Install the required packages:

   ```bash
   pip install python-dotenv langchain-openai langchain-core langchain-classic
   ```

3. Create a .env file in the project root with your API key:

   ```env
   OPENAI_API_KEY=your_openai_api_key_here
   ```

## Running the Chatbot

Start the interactive chatbot:

```bash
python chatbot.py
```

You can then type messages normally. Useful demo commands include:

- summarize: [text] to trigger summarization behavior
- shout: [text] to test a custom parser pipeline
- exit or quit to leave the session

## Running the Evaluation Script

To test the summarization tool with sample prompts:

```bash
python eval_bot.py
```

## Notes

The chatbot uses the gpt-4o-mini model by default. If you want to change the model, update the relevant configuration in chatbot.py.
