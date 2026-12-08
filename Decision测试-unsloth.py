# pip install typesafe-sdk
from typesafe_sdk import Choice, TypeSafeClient

with TypeSafeClient(base_url="http://127.0.0.1:8888", api_key="not-needed") as client:
    response = client.system_one(
        state="I was charged twice. Please fix this ASAP.",
        questions={
            "category": Choice(
                instructions="What is this ticket about?",
                criteria={
                    "billing": "Charges, refunds or invoices",
                    "technical": "Bugs or errors in the product",
                    "other": "Anything else"
                },
            ),
        },
    )

print(response.choices["category"].choice)