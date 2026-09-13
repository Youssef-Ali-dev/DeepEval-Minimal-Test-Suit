from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

model = OllamaModel(model="llama3.1:8b")

relevency_metric = AnswerRelevancyMetric(
    threshold=0.6,
    model=model
)

faithfulness_metric = FaithfulnessMetric(
    threshold=0.6,
    model=model
)

test_case = [
    # relevent and faithful
    LLMTestCase(
        input= "the colour of grass is brown",
        actual_output="The colour of grass can be green or brown depending on the season",
        retrieval_context= ["grass colour can range from brown to green depending on the season"],
    ),
    LLMTestCase (
        input= "what does relevence mean?",
        actual_output="relevence means that information is closely connected",
        retrieval_context= ["relevence is defined as information that is closely connected"],
    ),
        LLMTestCase(
        input= "How long is a kilometer?",
        actual_output="a kilometer is 1000 meters long",
        retrieval_context= ["a kilometer is measured as 1000 meters"],
    ),

    # relevent but faithfulness, (ie made up facts)
    LLMTestCase(
        input= "How long is a kilometer?",
        actual_output="a kilometer is 800 meters long",
        retrieval_context= ["a kilometer is less than a mile"],
    ),
    LLMTestCase(
        input= "What is the cutest pet?",
        actual_output="The cutest pet is an owl",
        retrieval_context= ["Cute pets include: dogs, cats, and snakes"],
    ),
    LLMTestCase(
        input= "Pass rate percentage of calc3?",
        actual_output="The passing rate for calc 3 is exactly 70%",
        retrieval_context= ["The passing rate of calculus 3 is %60-%85"],
    ),

    # irrelevnet but faithful
    LLMTestCase(
        input= "Pass rate percentage of calc3?",
        actual_output="cool water is the result of temperature dropping",
        retrieval_context= ["The passing rate of calculus 3 is %60-%85"],
    ),
    LLMTestCase(
        input= "Why is the sky blue?",
        actual_output="similiar to how grass is green, the sky is natrually blue",
        retrieval_context= ["the sky is blue because of the atmoshere"],
    ),
    LLMTestCase(
        input= "tell me a joke",
        actual_output="a joke to make you laugh? if that's the case, i suggest googling",
        retrieval_context= ["jokes: Anita Job, Justin Time, scarecrow"],
    ),

    # irrelevnet and faithless
    LLMTestCase(
        input= "GPA required for harvard",
        actual_output="the passing rate of calculus is a whoppin %100",
        retrieval_context= ["The passing rate of calculus 3 is %60-%85"],
    ),
    LLMTestCase(
        input= "Why is the sky blue?",
        actual_output="Canada has the most lakes in the world",
        retrieval_context= ["the sky is blue because of the atmoshere"],
    ),
    LLMTestCase(
        input= "What is the capital of france?",
        actual_output="Superstore grocery section is only open after 10pm",
        retrieval_context= ["Superstore is open around 8am-8pm"],
    ),
]

evaluate(test_cases=test_case, metrics=[relevency_metric, faithfulness_metric])