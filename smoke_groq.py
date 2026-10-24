import os
from openai import OpenAI

client = OpenAI(api_key=os.environ["GROQ_API_KEY"],
                base_url="https://api.groq.com/openai/v1")

prompt = ("You are grading an answer. Reference: 'Take iron tablets with water.' "
          "Answer: 'Take iron tablets with tea.' "
          "Reply only with JSON: {\"verdict\": \"pass\" or \"fail\"}")

for i in range(5):
    r = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        extra_body={"reasoning_effort": "low"},
    )
    print(r.choices[0].message.content, r.usage.total_tokens)