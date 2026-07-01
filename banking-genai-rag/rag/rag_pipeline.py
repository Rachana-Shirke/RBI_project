from langchain_core.prompts import PromptTemplate
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline
from typing import List, Dict


def build_llm():
    hf_pipeline = pipeline(
        "text2text-generation",
        model="google/flan-t5-base",
        max_length=256,
        temperature=0.2
    )
    return HuggingFacePipeline(pipeline=hf_pipeline)


def build_prompt():
    template = """
You are a banking regulatory assistant.

Use ONLY the context below to answer the question.
If the answer is not in the context, say "Information not available in RBI documents."

Context:
{context}

Question:
{question}

Answer:
"""
    return PromptTemplate(
        input_variables=["context", "question"],
        template=template
    )


def generate_answer(
    llm,
    prompt,
    query: str,
    retrieved_docs: List[Dict]
):
    context = "\n\n".join([doc["text"] for doc in retrieved_docs])
    final_prompt = prompt.format(context=context, question=query)
    return llm.invoke(final_prompt)
