"""Evaluation questions.

EVAL_SET is about the Transformer paper: `answer_substring` is text the right chunk
must contain (used by evaluate.py), `answer_mentions` are words the final answer must
contain (used by evaluate_answers.py).
"""

EVAL_SET = [
    {
        "question": "How many GPUs were used to train the models and for how long?",
        "expected_pages": [2, 7, 8],
        "answer_substring": "P100",
        "answer_mentions": ["8", "P100", "12 hours"],
    },
    {
        "question": "How is scaled dot-product attention defined?",
        "expected_pages": [3],
        "answer_substring": "weighted sum of the values",
        "answer_mentions": ["softmax"],
    },
    {
        "question": "What BLEU score did the big model achieve on English-to-German translation?",
        "expected_pages": [1, 8],
        "answer_substring": "28.4",
        "answer_mentions": ["28.4"],
    },
    {
        "question": "How many FLOPs did training the big model take?",
        "expected_pages": [8],
        "answer_substring": "28.4 41.0 2.3",
        "answer_mentions": ["2.3", "19"],
    },
    {
        "question": "What BLEU score did the big model get on English-to-French translation?",
        "expected_pages": [1, 8],
        "answer_substring": "41.0",
        "answer_mentions": ["41.0"],
    },
    {
        "question": "How many layers are in the encoder and decoder stacks?",
        "expected_pages": [2, 3],
        "answer_substring": "6 identical layers",
        "answer_mentions": ["6"],
    },
    {
        "question": "How many parallel attention heads does the base Transformer use?",
        "expected_pages": [5],
        "answer_substring": "8 parallel attention",
        "answer_mentions": ["8"],
    },
    {
        "question": "What is the dimensionality of the model's embeddings and sub-layer outputs?",
        "expected_pages": [3, 5],
        "answer_substring": "dmodel = 512",
        "answer_mentions": ["512"],
    },
    {
        "question": "Which optimizer was used during training?",
        "expected_pages": [7],
        "answer_substring": "adam optimizer",
        "answer_mentions": ["Adam"],
    },
    {
        "question": "How many warmup steps were used for the learning rate schedule?",
        "expected_pages": [7],
        "answer_substring": "4000",
        "answer_mentions": ["4000"],
    },
    {
        "question": "What dropout rate was applied during training of the base model?",
        "expected_pages": [7, 8],
        "answer_substring": "pdrop = 0.1",
        "answer_mentions": ["0.1"],
    },
    {
        "question": "What beam size and length penalty were used during inference?",
        "expected_pages": [8],
        "answer_substring": "beam size of 4",
        "answer_mentions": ["4", "0.6"],
    },
    {
        "question": "What hardware did the authors train on?",
        "expected_pages": [7],
        "answer_substring": "8 nvidia p100",
        "answer_mentions": ["8", "P100"],
    },
    {
        "question": "Why do they divide the dot products by a scaling factor?",
        "expected_pages": [4],
        "answer_substring": "extremely small gradients",
        "answer_mentions": ["softmax", "small gradients"],
    },
    {
        "question": "How long did it take to train the smaller base model?",
        "expected_pages": [7],
        "answer_substring": "12 hours",
        "answer_mentions": ["12 hours"],
    },
]

OFF_TOPIC = [
    "What is the capital of France?",
    "What is the best way to bake bread?",
    "Who won the football world cup in 2018?",
]

# Kept apart from OFF_TOPIC so that evaluate.py results stay comparable with older ones.
MORE_OFF_TOPIC = [
    "How do I train a dog to sit?",
    "Who is the president of Nepal?",
    "What is a transformer in an electrical substation?",
    "How do I learn a new language quickly?",
    "What is the best laptop for machine learning?",
    "How many layers does a wedding cake have?",
]

# Questions about a document as a whole. They fit any PDF.
BROAD = [
    "What is this document about?",
    "Summarize this document.",
    "What are the main conclusions?",
    "Who are the authors?",
    "What are the limitations?",
    "Explain this paper in simple terms",
]

# About lecture notes, "Introduction to Simulation", which are not in this repository.
SIMULATION_SET = [
    {
        "question": "What Greek word does the term system come from?",
        "answer_mentions": ["systema"],
    },
    {
        "question": "How many definitions of a system did Klir collect?",
        "answer_mentions": ["24"],
    },
    {
        "question": "What are the steps in a simulation study?",
        "answer_mentions": ["problem formulation", "data collection", "implementation"],
    },
    {
        "question": "What is the difference between verification and validation?",
        "answer_mentions": ["model right", "right model"],
    },
    {
        "question": "When should simulation not be used?",
        "answer_mentions": ["common sense"],
    },
    {
        "question": "What is Monte Carlo simulation?",
        "answer_mentions": ["random"],
    },
    {
        "question": "What is the difference between a deterministic and a stochastic model?",
        "answer_mentions": ["random"],
    },
    {
        "question": "What are the four phases of a simulation study?",
        "answer_mentions": ["model building", "running the model", "implementation"],
    },
    {
        "question": "What is the probability that the daily demand for cake is 35?",
        "answer_mentions": ["0.50"],
    },
    {
        "question": "Why are flight simulators used to train airline pilots?",
        "answer_mentions": ["real planes"],
    },
]
