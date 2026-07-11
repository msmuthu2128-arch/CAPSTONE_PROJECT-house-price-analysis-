import os
from google import genai
import json
from jsonschema import validate, ValidationError
import re

# Task 1

api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found.")

client = genai.Client(api_key=api_key)


def call_llm(system_prompt,
             user_prompt,
             temperature=0.0,
             max_tokens=512):

    prompt = system_prompt + "\n\n" + user_prompt

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt
    )

    return response.text



# Task 2

system_prompt = """
You are an AI assistant.
Return only valid JSON.
"""

inputs = [

    {
        "Overall Quality": 8,
        "Gr Living Area": 2200,
        "Garage Cars": 2,
        "Year Built": 2010,
        "Predicted Class": "High Price",
        "Probability": 0.94
    },

    {
        "Overall Quality": 5,
        "Gr Living Area": 1400,
        "Garage Cars": 1,
        "Year Built": 1995,
        "Predicted Class": "Low Price",
        "Probability": 0.28
    },

    {
        "Overall Quality": 7,
        "Gr Living Area": 1800,
        "Garage Cars": 2,
        "Year Built": 2005,
        "Predicted Class": "High Price",
        "Probability": 0.79
    }

]


record = inputs[0]

feature_text = "\n".join(
    f"{key}: {value}"
    for key, value in record.items()
    if key not in ["Predicted Class", "Probability"]
)

user_prompt = f"""
Feature Values:
{feature_text}

Predicted Class: {record["Predicted Class"]}
Prediction Probability: {record["Probability"]}

Explain the prediction in valid JSON only.
"""

response = call_llm(
    system_prompt,
    user_prompt,
    temperature=0
)

print(response)


# Task 3 

for i, record in enumerate(inputs, start=1):

    feature_text = "\n".join(
        f"{key}: {value}"
        for key, value in record.items()
        if key not in ["Predicted Class", "Probability"]
    )

    user_prompt = f"""
Feature Values:
{feature_text}

Predicted Class: {record["Predicted Class"]}
Prediction Probability: {record["Probability"]}

Explain the prediction in valid JSON only.
"""


    print("\nTemperature = 0")
    output0 = call_llm(
        system_prompt,
        user_prompt,
        temperature=0
    )
    print(output0)

    print("\nTemperature = 0.7")
    output07 = call_llm(
        system_prompt,
        user_prompt,
        temperature=0.7
    )
    print(output07)

# Task 4


schema = {

    "type": "object",

    "properties": {

        "prediction": {
            "type": "string"
        },

        "probability": {
            "type": "string"
        },

        "reason": {
            "type": "string"
        },

        "important_features": {
            "type": "string"
        },

        "recommendation": {
            "type": "string"
        }

    },

    "required": [

        "prediction",

        "probability",

        "reason",

        "important_features",

        "recommendation"

    ]

}

fallback = {

    "prediction": None,

    "probability": None,

    "reason": None,

    "important_features": None,

    "recommendation": None

}

print("\nTask 4 - Structured Output")

for i, record in enumerate(inputs, start=1):

    feature_text = "\n".join(
        f"{k}: {v}"
        for k, v in record.items()
        if k not in ["Predicted Class", "Probability"]
    )

    user_prompt = f"""
Feature Values:
{feature_text}

Predicted Class: {record["Predicted Class"]}

Prediction Probability: {record["Probability"]}

Explain the prediction in valid JSON only.
"""

    response = call_llm(
        system_prompt,
        user_prompt,
        temperature=0
    )

    print("\nRaw Response")

    print(response)

    try:

        data = json.loads(response.strip())

        validate(
            instance=data,
            schema=schema
        )

        print("Validation: PASS")

    except json.JSONDecodeError:

        print("Validation: FAIL (Invalid JSON)")

        data = fallback

    except ValidationError as e:

        print("Validation: FAIL")

        print(e.message)

        data = fallback

    print("\nFinal Output")

    print(data)

# Task 5

def has_pii(text):

    email_pattern = r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+'

    phone_pattern = r'\b\d{10}\b|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b'

    return bool(
        re.search(email_pattern, text) or
        re.search(phone_pattern, text)
    )
blocked_input = """
Customer Email: john@example.com

Overall Quality: 8
Gr Living Area: 2200
"""

if has_pii(blocked_input):

    print("Blocked Input")
    print("Input blocked: PII detected.")

else:

    response = call_llm(
        system_prompt,
        blocked_input,
        temperature=0
    )

    print(response)


input = """
Overall Quality: 8
Gr Living Area: 2200
Garage Cars: 2
Year Built: 2010
"""

if has_pii(input):

    print("Input blocked: PII detected.")

else:

    response = call_llm(
        system_prompt,
        input,
        temperature=0
    )

    print("\nSafe Input Response")

    print(response)

# Task 6 

for i, record in enumerate(inputs, start=1):

    feature_text = "\n".join(
        f"{key}: {value}"
        for key, value in record.items()
        if key not in ["Predicted Class", "Probability"]
    )

    user_prompt = f"""
Feature Values:
{feature_text}

Predicted Class: {record["Predicted Class"]}

Prediction Probability: {record["Probability"]}

Explain the prediction in valid JSON only.
"""

    print("\nInput")

    print(user_prompt)


    if has_pii(user_prompt):

        print("Pass/Block : BLOCK")

        print("Reason : PII detected")

        continue

    print("Pass/Block : PASS")


    response = call_llm(

        system_prompt,

        user_prompt,

        temperature=0

    )

    print("\nRaw LLM Response")

    print(response)

    try:

        data = json.loads(response.strip())

        validate(

            instance=data,

            schema=schema

        )

        status = "PASS"

    except json.JSONDecodeError:

        status = "FAIL"

        data = fallback

    except ValidationError:

        status = "FAIL"

        data = fallback

    print("\nValidation Status :", status)

    print("\nValidated JSON")

    print(data)