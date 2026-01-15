import argparse
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate

VECTOR_STORE_DIR = "chroma"

QA_PROMPT = """
Answer the question based only on the following context:

{context}

---

Answer the question based on the above context: {question}
"""


def run_cli():
    args = parse_cli_args()
    user_question = args.user_question

    vector_db = load_vector_database()
    search_results = search_similar_docs(vector_db, user_question)

    if not search_results or search_results[0][1] < 0.7:
        print("Unable to find matching results.")
        return

    combined_context = build_context(search_results)
    final_prompt = format_prompt(combined_context, user_question)

    answer = query_llm(final_prompt)
    source_list = extract_sources(search_results)

    print(format_output(answer, source_list))


def parse_cli_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("user_question", type=str, help="Question to ask the knowledge base")
    return parser.parse_args()


def load_vector_database():
    embeddings = OpenAIEmbeddings()
    return Chroma(
        persist_directory=VECTOR_STORE_DIR,
        embedding_function=embeddings
    )


def search_similar_docs(db, question: str):
    return db.similarity_search_with_relevance_scores(question, k=3)


def build_context(results):
    return "\n\n---\n\n".join(
        doc.page_content for doc, _score in results
    )


def format_prompt(context: str, question: str):
    template = ChatPromptTemplate.from_template(QA_PROMPT)
    return template.format(context=context, question=question)


def query_llm(prompt: str):
    llm = ChatOpenAI()
    return llm.invoke(prompt)


def extract_sources(results):
    return [doc.metadata.get("source") for doc, _score in results]


def format_output(answer, sources):
    return f"Response: {answer}\nSources: {sources}"


if __name__ == "__main__":
    run_cli()
