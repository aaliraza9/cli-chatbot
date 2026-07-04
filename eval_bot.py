import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains import LLMChain

# 1. Setup the evaluation model
load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0) # Low temperature for accurate grading

# 2. Re-import your chatbot tool function to test it
from chatbot import summarize_text

# 3. Create a test dataset (Input text vs. Expected criteria)
test_inputs = [
    "Artificial intelligence is transforming industries. Healthcare uses it for diagnostics. Finance uses it to detect fraud. Retail uses it for inventory. It is growing rapidly.",
    "LangChain is an open-source framework designed to simplify the creation of applications using large language models. It provides wrapper tools, memory pipelines, and easy agent configurations."
]

# 4. Build a QA Evaluation Prompt (An LLM evaluating another LLM)
eval_prompt_template = ChatPromptTemplate.from_template(
    "You are a Quality Assurance Evaluator.\n"
    "Review the following generated summary and determine if it strictly follows the rule: 'Must be cleanly written in exactly two sentences or less'.\n\n"
    "Generated Summary: {summary}\n\n"
    "Respond with exactly one word: 'PASSED' or 'FAILED', followed by a one-sentence reason."
)
eval_chain = LLMChain(llm=llm, prompt=eval_prompt_template)

# 5. Run the Automated Evaluation Loop
print("🧪 Starting Automated LLM Evaluation Suite...\n")

for i, text in enumerate(test_inputs, 1):
    print(f"--- Test Case {i} ---")
    print(f"Original Text: {text[:60]}...")
    
    # Run the chatbot's summarizer function
    generated_summary = summarize_text(text)
    print(f"Bot Output Summary: {generated_summary}")
    
    # Evaluate the output using our grader chain
    eval_result = eval_chain.run(summary=generated_summary)
    print(f"Evaluation Verdict: {eval_result}\n")

print("✅ Evaluation complete.")