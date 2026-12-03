from neo4j import GraphDatabase

URI = "bolt://localhost:7690"
USERNAME = "neo4j"
PASSWORD = "Hasna123!"

driver = GraphDatabase.driver(
    URI,
    auth=(USERNAME, PASSWORD)
)

driver.verify_connectivity()

print("Connected successfully to Neo4j!")