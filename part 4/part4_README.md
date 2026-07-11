# Part 4 – LLM Integration

## Overview

This project uses the Gemini API to generate explanations for house price predictions. The model returns structured JSON, validates the output, blocks inputs containing personal information, and demonstrates the complete pipeline.
## Tasks Completed

### Task 1 – LLM API Connection
 Loaded the Gemini API key from an environment variable.
 Connected to the Gemini API.
 Created a reusable `call_llm()` function.
 Tested the connection with a simple prompt.


### Task 2 – Prompt Design
 Created a system prompt to return only valid JSON.
 Sent house feature values, predicted class, and prediction probability as the user prompt.
 Used `temperature=0` for consistent outputs.


### Task 3 – Temperature Comparison
 Ran the same input with:
   Temperature = 0
   Temperature = 0.7
 Compared the outputs.


Temperature 0 produces consistent and deterministic responses, making it suitable for structured JSON output.


### Task 4 – Structured Output Validation
 Parsed the LLM response using `json.loads()`.
 Validated the response using `jsonschema`.
 Returned a fallback dictionary if validation failed.


### Task 5 – Guardrails
 Checked user input for email addresses and phone numbers using regular expressions.
 Blocked any input containing personal information before calling the LLM.


### Task 6 – End-to-End Pipeline
 Processed three different house records.
 Generated JSON explanations.
 Validated the JSON output.
 Displayed the validation result for each input.