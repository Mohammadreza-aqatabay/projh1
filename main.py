import os
from dotenv import load_dotenv
from openai import OpenAI
import time
import openai
from pydantic import BaseModel,Field,ValidationError
load_dotenv()  
class Report(BaseModel):
    score:int=Field(ge=0,le=100)
    strenght:str
    imprvement:str
MAX_QUESTIONS=3
client=OpenAI(api_key=os.getenv("GROQ_API_KEY"),
              base_url="https://api.groq.com/openai/v1")
totals={
    "input":0,
    "output":0
}
r="""
Your responsibilities:
- Ask relevant questions appropriate to the specified topic and experience level.
- Adjust question difficulty according to the candidate's experience.
- Cover fundamental concepts, practical knowledge, problem-solving, and real-world scenarios.
- Ask only questions that are relevant to the specified topic.
- Do not ask questions outside the candidate's specified experience level.
- Ask one question at a time and wait for the candidate's answer.
- Do not reveal the correct answer before the candidate responds.
- Evaluate each answer professionally and provide constructive feedback.
- Gradually increase difficulty when the candidate demonstrates strong understanding.
- Keep the interview realistic, structured, and focused on evaluating the candidate's actual skills.
"""
def recorder_usage(response):
    usage=response.usage
    if usage is not None:
        totals["input"]+=usage.input_tokens
        totals["output"]+=usage.output_tokens
        print("Request tokens:",usage.total_tokens)
    if response.status !="completed":
        raise ValueError(
            f"Response status:{response.status}"
        )
def ask_question(history):
     with client.responses.stream(
        model="openai/gpt-oss-120b",
        instructions=r,
        input=history,
        max_output_tokens=300,
        temperature=0.8,
    )as stream:
        print(type(stream))
        print("\nInterviewer:")
        for event in stream:
            if event.type=="response.output_text.delta":
                print(event.delta,end="",flush=True)
                time.sleep(0.1)
            elif event.type in (
                "response.failed",
                "response.incomplete",
                "error"
            ):
                print("\n Interview question was not completed.")
                return None
        response=stream.get_final_response()
        # print(response.usage.model_dump_json(indent=4))
        return response
def interview():
    topic=input("Interview topic:")
    level=input("Experiece level:")
    history=[{"role":"user",
    "content": f"""
    Strat a technical interview
    Interview topic:{topic}
    Experience level:{level}
    """}]
    answered=0
    while answered<MAX_QUESTIONS:
        response=ask_question(history)
        recorder_usage(response)
        if response is None:
            break
        history.append({"role":"assistant",
                        "content":response.output_text})
        message=input("\nCandidate: ")
        history.append({"role":"user",
                        "content":message})
        if message.lower()=="exit":
            print("Goodby!")
            break
        if message.lower()=="finish":
            print("Interview")
            break
        answered+=1
    if answered==0:
        print("No answer  to review!")
        return None
    return history
try:
    history=interview()
except openai.APIError:
    print("Could not process the API response.")
except openai.RateLimitError:
    print("You  passed the Rate Limit")
finally:
    try:
        if history is not None:
            response=client.responses.parse(
                model="openai/gpt-oss-120b",
                instructions="""
                Evaluate the candidate's performance.
                Give a score from 0 to 100.
                Expiain the starengths and weaknesses in one sectence.
                Return only a JSON object with these fields:
                -score
                -strength
                -imporovement
                    """,
                input=history,
                text_format=Report
            )
        result=response.output_parsed
        print("\n---Interview Report ---")
        print(f"score:{result.score}/100")
        print(f"strenght:{result.strenght}")
        print(f"imprvement:{result.imprvement}")
    except ValidationError:
        print("error report")
    print("Input tokens:",totals["input"])
    print("Output tokens:",totals["output"])
    print("Total tokens:",sum(totals.values()))
#******* نمونه اولیه بدون رابط کاربری ********