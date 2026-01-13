import json
import os
from langchain_classic.chains import RetrievalQA
from langchain_community.graphs import Neo4jGraph as CommunityNeo4jGraph
from langchain_neo4j import Neo4jGraph
from langchain_neo4j import Neo4jVector
from langchain_openai import ChatOpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_classic.chains import GraphCypherQAChain



def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        lines = iter(handle)
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if key == "IMPORT_QUERY" and value.startswith("{") and not value.endswith("}"):
                parts = [value]
                for next_line in lines:
                    next_line = next_line.strip()
                    parts.append(next_line)
                    if next_line.endswith("}"):
                        break
                value = "\n".join(parts)
                os.environ[key] = value
                continue
            if key == "IMPORT_QUERY":
                os.environ[key] = value
            else:
                os.environ.setdefault(key, value)


load_dotenv()

neo4j_url = os.environ.get("URL", "")
neo4j_username = os.environ.get("USERNAME", "")
neo4j_password = os.environ.get("PASSWORD", "")

graph = Neo4jGraph(
    url=neo4j_url,
    username=neo4j_username,
    password=neo4j_password,
)

cypher_graph = CommunityNeo4jGraph(
    url=neo4j_url,
    username=neo4j_username,
    password=neo4j_password,
)

import_query_payload = os.environ.get("IMPORT_QUERY", "").strip()
try:
    import_query = json.loads(import_query_payload)["query"]
except ValueError:
    import_query = import_query_payload

graph.query(import_query)
cypher_graph.query(import_query)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

vector_index = Neo4jVector.from_existing_graph(
    OpenAIEmbeddings(),
    url=neo4j_url,
    username=neo4j_username,
    password=neo4j_password,
    index_name='tasks',
    node_label="Task",
    text_node_properties=['name', 'description', 'status'],
    embedding_node_property= 'embedding',
)

# raw output of query from vector index
respond=vector_index.similarity_search(
    "How will RecommendationService be updated?"
)
print(respond[0].page_content)
# name: BugFix
# description: Add a new feature to RecommendationService to provide …
# status: In Progress

vector_qa = RetrievalQA.from_chain_type(
    llm=ChatOpenAI(),
    chain_type="stuff",
    retriever=vector_index.as_retriever()
)

# Vector query output put through LLM and returned in natural language format
answer = vector_qa.run(
    "How will RecommendationService be updated?"
)
print(answer)
# The RecommendationService is currently being updated to include a new feature
# that will provide more personalized and accurate product recommendations to
# users. This update involves leveraging user behavior and preference data to 
# enhance the recommendation algorithm. The status of this update is currently 
# in progress.


cypher_graph.refresh_schema()

cypher_chain = GraphCypherQAChain.from_llm(
    cypher_llm = ChatOpenAI(temperature=0, model_name= "gpt-4"),
    qa_llm = ChatOpenAI(temperature=0), graph=cypher_graph, verbose=True,
)

cypher_chain.run(
    "Which team has the most open tasks?"
)
