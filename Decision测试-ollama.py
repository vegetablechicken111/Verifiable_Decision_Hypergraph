# pip install ollama
import ollama

response = ollama.systemone(
    model="nemotron-3.5-decision",
    state="这个票务系统又出错了",
    questions={
        "category": {
            "type": "choice",
            "instructions": "What is this ticket about?",
            "criteria": {
                "billing": "Charges, refunds or invoices",
                "technical": "Bugs or errors in the product",
                "other": "Anything else",
            },
        },
    },
)

print(response.answers["category"].choice)