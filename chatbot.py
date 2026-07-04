import os
from dotenv import load_dotenv
# Updated Imports for LangChain 0.3+
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import BaseOutputParser

# Legacy chains and agents are safely housed here
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import LLMChain
from langchain_classic.agents import initialize_agent, Tool, AgentType

# 1. Load Environment & Initialize Model
load_dotenv()
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("Please set your OPENAI_API_KEY in the .env file")


def evaluate_output(output_text: str, criteria: str) -> str:
    """Centralized Quality Control Guardrail.
    
    Takes any generated text and matches it against a specific rule.
    Returns: 'PASS' or 'FAIL'
    """
    eval_prompt = ChatPromptTemplate.from_template(
        "You are a Quality Control bot. Check if the following text strictly adheres to this rule:\n"
        "Rule: {criteria}\n\n"
        "Text to review: {text}\n\n"
        "Respond with exactly 'PASS' or 'FAIL' and nothing else."
    )
    eval_chain = LLMChain(llm=llm, prompt=eval_prompt)
    verdict = eval_chain.run(text=output_text, criteria=criteria).strip()
    return verdict

# Using gpt-4o-mini as a robust, cost-effective default
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
# llm = ChatOpenAI(model="gpt-5-mini", temperature=0.7)

# =====================================================================
# 2. COURSE TOPICS: Parsers, Transforming & Iterative Prompting
# =====================================================================
class UpperCaseParser(BaseOutputParser[str]):
    """Demonstrating LangChain Parsers & Prompt Engineering Transforming."""
    def parse(self, text: str) -> str:
        # Transforming: Change text tone/style dynamically
        return text.strip().upper()

# =====================================================================
# 3. COURSE TOPICS: Prompt Engineering Techniques (Tools for Agent)
# =====================================================================
def summarize_text(text: str) -> str:
    """Prompt Engineering: Summarizing."""
    prompt = ChatPromptTemplate.from_template("Summarize the following text cleanly in two sentences:\n\n{text}")
    chain = LLMChain(llm=llm, prompt=prompt)
    generated_summary = chain.run(text=text)

    # Run the centralized guardrail
    rule = "Must be cleanly written in exactly two sentences or less."
    if evaluate_output(generated_summary, rule) == "PASS":
        return f"{generated_summary}\n\n[🛡️ QC: PASSED]"
    return f"{generated_summary}\n\n[⚠️ QC: FAILED - Formatting error]"

def infer_sentiment(text: str) -> str:
    """Prompt Engineering: Inferring."""
    prompt = ChatPromptTemplate.from_template("Infer the primary emotional sentiment and 3 key keywords from this text. Format: [Sentiment] - Keywords:\n\n{text}")
    chain = LLMChain(llm=llm, prompt=prompt)
    generated_sentiment = chain.run(text=text)

    # Run the exact same guardrail with a completely different rule!
    rule = "Must strictly match the format: [Sentiment] - Keywords:"
    if evaluate_output(generated_sentiment, rule) == "PASS":
        return f"{generated_sentiment}\n\n[🛡️ QC: PASSED]"
    return f"{generated_sentiment}\n\n[⚠️ QC: FAILED - Incorrect layout]"

def expand_concept(text: str) -> str:
    """Prompt Engineering: Expanding."""
    prompt = ChatPromptTemplate.from_template("Expand on this concept by providing a real-world analogy and a deeper architectural explanation:\n\n{text}")
    chain = LLMChain(llm=llm, prompt=prompt)
    generated_expansion = chain.run(text=text)

    # Run the centralized guardrail
    rule = "Must provide a real-world analogy and a deeper architectural explanation."
    if evaluate_output(generated_expansion, rule) == "PASS":
        return f"{generated_expansion}\n\n[🛡️ QC: PASSED]"
    return f"{generated_expansion}\n\n[⚠️ QC: FAILED - Incomplete expansion]"

def wiki_search(text: str) -> str:
    """Prompt Engineering: Searching."""
    prompt = ChatPromptTemplate.from_template("Search Wikipedia for relevant information on this topic and summarize the key points in 3 bullets point :\n\n{text}")
    chain = LLMChain(llm=llm, prompt=prompt)
    generated_wiki_info = chain.run(text=text)

    # Run the centralized guardrail
    rule = "Must summarize the key points in exactly 3 bullet points."
    if evaluate_output(generated_wiki_info, rule) == "PASS":
        return f"{generated_wiki_info}\n\n[🛡️ QC: PASSED]"
    return f"{generated_wiki_info}\n\n[⚠️ QC: FAILED - Incorrect formatting]"

# Define Tools to pass to our LangChain Agent
tools = [
    Tool(
        name="Summarizer",
        func=summarize_text,
        description="Useful when the user explicitly asks to summarize a long piece of text, book chapter, or article."
    ),
    Tool(
        name="SentimentInferer",
        func=infer_sentiment,
        description="Useful when the user wants to infer, analyze, or detect the underlying sentiment, emotion, or tone of a statement."
    ),
    Tool(
        name="ConceptExpander",
        func=expand_concept,
        description="Useful when the user asks to expand on a brief idea, or wants an analogy/deeper explanation of a concept."
    ),
    Tool(
        name="WikiSearch",
        func=wiki_search,
        description="Useful when the user wants to search Wikipedia for relevant information on a topic."
    )

]

# =====================================================================
# 4. COURSE TOPICS: Memory, Chains, and Agents
# =====================================================================

# Memory setup: using ChatMessageHistory context window via ConversationBufferMemory
# memory_key matches the placeholder in our prompt agent layout
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# Main System Prompt demonstrating Iterative prompt engineering structures
system_prompt = (
    "You are an advanced AI Learning Companion. Your goal is to help the user learn complex concepts. "
    "You have access to specialized tools for Summarizing, Inferring, and Expanding. "
    "Always maintain a supportive, educational tone. Use the chat history to stay context-aware."
)

# Initialize the conversational agent framework
agent_executor = initialize_agent(
    tools=tools,
    llm=llm,
    agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
    verbose=False,  # Set to True if you want to see the agent's internal "thinking" chain
    memory=memory,
    handle_parsing_errors=True
)

# Insert the base system instructions dynamically into the agent context
agent_executor.agent.llm_chain.prompt.messages[0].prompt.template = system_prompt


# =====================================================================
# 5. CLI Execution Loop
# =====================================================================
def run_cli_chatbot():
    print("=" * 60)
    print("🤖 Welcome to your LangChain + DeepLearning.AI Practice Chatbot!")
    print("Type your message to chat normally with memory.")
    print("Special Commands:")
    print("  - Type 'summarize: [text]' to force the summarization prompt trick.")
    print("  - Type 'shout: [text]' to test custom Parsers & Text Transformation.")
    print("  - Type 'exit' or 'quit' to end the session.")
    print("=" * 60)

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
                
            if user_input.lower() in ['exit', 'quit']:
                print("Goodbye! Keep building!")
                break

            # Demonstration of explicit Parsing/Transforming custom pipeline
            if user_input.lower().startswith("shout:"):
                raw_text = user_input[6:]
                # Explicit chain layout: Prompt -> LLM -> Parser
                transform_prompt = ChatPromptTemplate.from_template("Rewrite this text to sound highly enthusiastic: {text}")
                custom_chain = transform_prompt | llm | UpperCaseParser()
                response = custom_chain.invoke({"text": raw_text})
                print(f"\nBot (Transformed & Parsed): {response}")
                continue

            # Standard chat interaction running through the Agent + Memory loop
            # This seamlessly triggers Q&A, Tools (Summarize/Infer/Expand), and retains history
            response = agent_executor.run(input=user_input)
            print(f"\nBot: {response}")

        except Exception as e:
            print(f"\nAn error occurred: {e}")

if __name__ == "__main__":
    run_cli_chatbot()