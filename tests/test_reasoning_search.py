import pytest
import torch
import torch.nn as nn
from typing import List

from src.llm.config import GPTConfig
from src.llm.model import GPTLanguageModel
from src.llm.reasoning_search import (
    ReasoningStep,
    ReasoningStepParser,
    ProcessRewardModel,
    BestOfNSearcher,
    MajorityVotingAggregator,
    SelfCorrectionEngine,
    TreeOfThoughtsSearcher,
    TrajectoryResult
)


def test_step_parser_numbered_and_paragraphs():
    parser = ReasoningStepParser(min_step_chars=10)
    
    # 1. Numbered steps
    text_numbered = "Step 1: Compute 5 + 5 which equals 10.\nStep 2: Multiply 10 by 3 to get 30."
    steps = parser.parse_steps(text_numbered)
    assert len(steps) == 2
    assert "5 + 5" in steps[0].text
    assert "10 by 3" in steps[1].text
    assert steps[0].step_idx == 1
    assert steps[1].step_idx == 2

    # 2. Paragraph split
    text_paras = "First we analyze the core premise and definitions.\n\nNext we perform the substitution and compute the final sum."
    steps_paras = parser.parse_steps(text_paras)
    assert len(steps_paras) == 2
    assert "core premise" in steps_paras[0].text
    assert "substitution" in steps_paras[1].text

    # 3. Empty or short
    assert parser.parse_steps("") == []


def test_prm_arithmetic_verification():
    prm = ProcessRewardModel()

    # Valid arithmetic
    score_valid, err_valid = prm.verify_arithmetic("We compute 14 + 18 = 32 and then 32 * 2 = 64.")
    assert score_valid == 1.0
    assert err_valid is None

    # Invalid arithmetic
    score_invalid, err_invalid = prm.verify_arithmetic("We compute 14 + 18 = 30 and then 30 * 2 = 60.")
    assert score_invalid == 0.5  # 14+18=30 is wrong, 30*2=60 is right
    assert err_invalid is not None
    assert "14 + 18 != 30" in err_invalid


def test_prm_reflection_and_repetition():
    prm = ProcessRewardModel()

    # Reflection detection
    score_refl, desc = prm.detect_reflection("Wait, let me check the previous calculation.")
    assert score_refl == 1.0
    assert "reflection" in desc

    score_normal, _ = prm.detect_reflection("Now we continue to step 3.")
    assert score_normal < 1.0

    # Repetition penalty
    step1 = ReasoningStep(step_idx=1, text="We calculate the intermediate value of X which equals 42.")
    step2 = ReasoningStep(step_idx=2, text="We calculate the intermediate value of X which equals 42.")
    rep_score, rep_critique = prm.detect_repetition(step2.text, [step1])
    assert rep_score < 0.5
    assert rep_critique is not None
    assert "repetition" in rep_critique.lower()


def test_best_of_n_searcher():
    parser = ReasoningStepParser()
    prm = ProcessRewardModel()
    searcher = BestOfNSearcher(parser=parser, prm=prm)

    completions = [
        # Correct with reflection and valid math
        "<think>Step 1: Wait, let me check 10 + 5 = 15.\n\nStep 2: 15 * 2 = 30.</think><answer>30</answer>",
        # Flawed math
        "<think>Step 1: 10 + 5 = 20.\n\nStep 2: 20 * 2 = 40.</think><answer>40</answer>",
        # Missing tags
        "The answer is 30 without any tags."
    ]

    best, all_results = searcher.select_best(completions, ground_truth="30")
    
    assert len(all_results) == 3
    assert best.extracted_answer == "30"
    assert best.format_score == 1.0
    assert best.composite_score > all_results[1].composite_score
    assert best.composite_score > all_results[2].composite_score


def test_majority_voting_aggregator():
    aggregator = MajorityVotingAggregator()

    # Test normalization
    assert aggregator.normalize_answer("42.0") == "42"
    assert aggregator.normalize_answer(" 42. ") == "42"
    assert aggregator.normalize_answer("Paris") == "paris"

    # Create dummy trajectories
    traj1 = TrajectoryResult(
        raw_completion="<think>t1</think><answer>42</answer>",
        steps=[],
        extracted_think="t1",
        extracted_answer="42",
        composite_score=0.9
    )
    traj2 = TrajectoryResult(
        raw_completion="<think>t2</think><answer>42.0</answer>",
        steps=[],
        extracted_think="t2",
        extracted_answer="42.0",
        composite_score=0.8
    )
    traj3 = TrajectoryResult(
        raw_completion="<think>t3</think><answer>100</answer>",
        steps=[],
        extracted_think="t3",
        extracted_answer="100",
        composite_score=0.7
    )

    # Aggregation
    result = aggregator.aggregate([traj1, traj2, traj3], weighted=True)
    assert result["winner"] == "42"
    assert result["total_samples"] == 3
    assert result["confidence"] > 0.6  # 42 has majority weight (0.9 + 0.8) out of (0.9 + 0.8 + 0.7)


def test_self_correction_engine():
    prm = ProcessRewardModel()
    searcher = BestOfNSearcher(prm=prm)
    engine = SelfCorrectionEngine(prm=prm, searcher=searcher, max_correction_turns=2)

    # Initial flawed completion
    flawed = "<think>Step 1: 5 + 5 = 12.\n\nStep 2: 12 * 2 = 24.</think><answer>24</answer>"
    traj_flawed = searcher.evaluate_completion(flawed, ground_truth="20")
    
    needs_corr, critique = engine.critique_trajectory(traj_flawed)
    assert needs_corr is True
    assert "Arithmetic error" in critique

    # Mock generator correcting the answer
    def mock_generator(prompt: str) -> str:
        assert "Critique & Verification Feedback" in prompt
        return "<think>Step 1: Wait, 5 + 5 = 10.\n\nStep 2: 10 * 2 = 20.</think><answer>20</answer>"

    res = engine.refine(
        problem="What is (5 + 5) * 2?",
        initial_completion=flawed,
        generator_fn=mock_generator,
        ground_truth="20"
    )

    assert res["improved"] is True
    assert res["final_trajectory"].extracted_answer == "20"
    assert res["turns_taken"] == 1


def test_tree_of_thoughts_searcher():
    prm = ProcessRewardModel()
    tot = TreeOfThoughtsSearcher(prm=prm, beam_width=2, max_depth=2)

    def step_generator(prompt: str, current_path: List[ReasoningStep]) -> List[str]:
        if not current_path:
            return [
                "Step 1: 10 + 10 = 20.",        # Correct
                "Step 1: 10 + 10 = 25."         # Flawed
            ]
        else:
            return [
                "Step 2: 20 * 2 = 40. <answer>40</answer>",
                "Step 2: 20 * 2 = 45. <answer>45</answer>"
            ]

    best_path = tot.search("Solve (10 + 10) * 2", step_generator)
    assert len(best_path) == 2
    assert "10 + 10 = 20" in best_path[0].text
    assert "20 * 2 = 40" in best_path[1].text


def test_integration_with_gpt_language_model():
    config = GPTConfig(
        n_layer=2,
        n_head=2,
        n_embd=32,
        vocab_size=50,
        block_size=16
    )
    model = GPTLanguageModel(config)
    model.eval()

    # Generate sample tokens
    input_ids = torch.randint(0, 50, (1, 4))
    with torch.no_grad():
        out = model.generate(input_ids, max_new_tokens=4)
    assert out.shape == (1, 8)
