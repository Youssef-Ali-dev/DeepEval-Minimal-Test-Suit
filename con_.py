from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric
from deepeval import evaluate

# setup llama judge
judge = OllamaModel(model="llama3.1:8b")

# write metrics
metric = ContextualRecallMetric(threshold=0.6, model=judge, verbose_mode=True)

# test cases 
test_case = LLMTestCase(
    input="what ingrediants does an apple pie need",
    actual_output="apple, sugar",
    expected_output="apples, sweetener, thickener, sugar",
    retrieval_context=["sugar and sweetener"]
)

# evaluate code
evaluate(test_cases=[test_case], metrics=[metric])