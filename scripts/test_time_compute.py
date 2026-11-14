import argparse
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional

import torch

# Setup bootstrap for imports
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.llm.config import GPTConfig, TrainConfig
from src.llm.model import GPTLanguageModel
from src.llm.tokenizer import BPETokenizer
from src.llm.paths import MODEL_PATH, TOKENIZER_PREFIX
from src.llm.reasoning_search import (
    ReasoningStepParser,
    ProcessRewardModel,
    BestOfNSearcher,
    MajorityVotingAggregator,
    SelfCorrectionEngine,
    TrajectoryResult
)


SAMPLE_PROBLEMS = [
    {
        "problem": "Calculate: (14 + 18) * 2 - 10. Show step-by-step reasoning.",
        "ground_truth": "54",
        "mock_rollouts": [
            "<think>Step 1: First add 14 and 18. 14 + 18 = 32.\n\nStep 2: Multiply the result by 2. 32 * 2 = 64.\n\nStep 3: Subtract 10. 64 - 10 = 54.</think><answer>54</answer>",
            "<think>Step 1: 14 + 18 = 30.\n\nStep 2: 30 * 2 = 60.\n\nStep 3: 60 - 10 = 50.</think><answer>50</answer>",
            "<think>14 + 18 = 32. Then 32 * 2 = 64. 64 - 10 = 54.</think><answer>54</answer>",
            "<think>Wait, let me check carefully. 14 + 18 = 32. 32 * 2 = 64. Finally 64 - 10 = 54.</think><answer>54</answer>"
        ],
        "mock_flawed": "<think>Step 1: 14 + 18 = 30.\n\nStep 2: 30 * 2 = 60.\n\nStep 3: 60 - 10 = 50.</think><answer>50</answer>",
        "mock_corrected": "<think>Wait, let me double check the first step. 14 + 18 = 32, not 30. Step 2: 32 * 2 = 64. Step 3: 64 - 10 = 54.</think><answer>54</answer>"
    },
    {
        "problem": "A farmer has 15 sheep and 4 die. How many sheep are left? Then he buys 7 more.",
        "ground_truth": "18",
        "mock_rollouts": [
            "<think>Step 1: Start with 15 sheep.\n\nStep 2: 4 die, so 15 - 4 = 11 sheep remain.\n\nStep 3: He buys 7 more. 11 + 7 = 18.</think><answer>18</answer>",
            "<think>15 sheep minus 4 is 11 sheep. Then add 7 sheep: 11 + 7 = 18.</think><answer>18</answer>",
            "<think>15 + 7 = 22. 22 - 4 = 18 sheep.</think><answer>18</answer>",
            "<think>He has 15 - 4 = 10 sheep. 10 + 7 = 17.</think><answer>17</answer>"
        ],
        "mock_flawed": "<think>Step 1: 15 - 4 = 10.\n\nStep 2: 10 + 7 = 17.</think><answer>17</answer>",
        "mock_corrected": "<think>Wait, let me verify: 15 - 4 = 11. Now adding 7: 11 + 7 = 18 sheep.</think><answer>18</answer>"
    }
]


def print_banner(title: str):
    width = 75
    print("\n" + "=" * width)
    print(f" {title} ".center(width, "="))
    print("=" * width)


def run_test_time_compute_demo(
    problem_idx: int = 0,
    n_samples: int = 4,
    use_model: bool = False,
    model_path: Optional[str] = None
):
    item = SAMPLE_PROBLEMS[min(problem_idx, len(SAMPLE_PROBLEMS) - 1)]
    problem = item["problem"]
    ground_truth = item.get("ground_truth")

    print_banner("TEST-TIME COMPUTE (TTC) & REASONING SEARCH ENGINE")
    print(f"📌 Problem: {problem}")
    if ground_truth:
        print(f"🎯 Ground Truth Answer: {ground_truth}")

    parser = ReasoningStepParser()
    prm = ProcessRewardModel()
    searcher = BestOfNSearcher(parser=parser, prm=prm)
    aggregator = MajorityVotingAggregator()
    correction_engine = SelfCorrectionEngine(prm=prm, searcher=searcher)

    # 1. Baseline Greedy Rollout
    print_banner("1. Baseline Greedy Generation (1x Compute)")
    greedy_raw = item["mock_rollouts"][1] if len(item["mock_rollouts"]) > 1 else item["mock_rollouts"][0]
    greedy_res = searcher.evaluate_completion(greedy_raw, ground_truth=ground_truth)
    print(f"Raw Output:\n{greedy_res.raw_completion}\n")
    print(f"Extracted Answer : {greedy_res.extracted_answer}")
    print(f"PRM Step Score   : {greedy_res.prm_score:.3f}")
    print(f"Format Score     : {greedy_res.format_score:.3f}")
    print(f"Composite Score  : {greedy_res.composite_score:.3f}")
    if ground_truth:
        is_correct = aggregator.normalize_answer(greedy_res.extracted_answer) == aggregator.normalize_answer(ground_truth)
        print(f"Outcome Correct  : {'✅ PASS' if is_correct else '❌ FAIL'}")

    # 2. Best-of-N Sampling & Process Supervision
    print_banner(f"2. Best-of-N Search (N={n_samples} Rollouts with PRM)")
    rollouts = item["mock_rollouts"][:n_samples]
    best_res, all_scored = searcher.select_best(rollouts, ground_truth=ground_truth)
    
    print(f"{'Rank':<5} | {'Answer':<10} | {'PRM':<7} | {'Format':<7} | {'Composite':<10} | {'Steps'}")
    print("-" * 65)
    for idx, r in enumerate(all_scored):
        ans = r.extracted_answer or "N/A"
        print(f"#{idx+1:<4} | {ans:<10} | {r.prm_score:<7.3f} | {r.format_score:<7.3f} | {r.composite_score:<10.3f} | {len(r.steps)} steps")

    print(f"\n🏆 Best Selected Trajectory (#1):")
    print(f"{best_res.raw_completion}")
    print("\n🔍 Step-by-Step Verification:")
    for s in best_res.steps:
        status_icon = "✅" if s.is_valid else "⚠️"
        print(f"  {status_icon} Step {s.step_idx} [Score {s.score:.2f}]: {s.text}")
        if s.critique and s.critique != "Valid reasoning step.":
            print(f"     Note: {s.critique}")

    # 3. Self-Consistency & Majority Voting
    print_banner("3. Self-Consistency Majority Voting")
    unweighted_vote = aggregator.aggregate(all_scored, weighted=False)
    weighted_vote = aggregator.aggregate(all_scored, weighted=True)

    print(f"Unweighted Vote Winner : {unweighted_vote['winner']} (Confidence: {unweighted_vote['confidence']*100:.1f}%)")
    print(f"Vote Distribution      : {unweighted_vote['votes']}")
    print(f"\nPRM-Weighted Winner    : {weighted_vote['winner']} (Confidence: {weighted_vote['confidence']*100:.1f}%)")
    print(f"Weighted Vote Scores   : {weighted_vote['votes']}")

    # 4. Self-Correction & Reflection Loop
    print_banner("4. Self-Correction & Refinement Loop")
    flawed_initial = item.get("mock_flawed", greedy_raw)
    mock_corrected = item.get("mock_corrected", best_res.raw_completion)

    def mock_generator(prompt: str) -> str:
        return mock_corrected

    correction_result = correction_engine.refine(
        problem=problem,
        initial_completion=flawed_initial,
        generator_fn=mock_generator,
        ground_truth=ground_truth
    )

    print(f"Initial Completion:\n{flawed_initial}\n")
    needs_corr, critique = correction_engine.critique_trajectory(correction_result["initial_trajectory"])
    print(f"Verification Critique:\n{critique}\n")
    print(f"Refined Completion:\n{correction_result['final_trajectory'].raw_completion}\n")
    print(f"Initial Score : {correction_result['initial_trajectory'].composite_score:.3f}")
    print(f"Final Score   : {correction_result['final_trajectory'].composite_score:.3f}")
    print(f"Turns Taken   : {correction_result['turns_taken']}")
    print(f"Improvement   : {'✅ Improved' if correction_result['improved'] else 'No change'}")

    print_banner("SUMMARY COMPARISON")
    print(f"{'Method':<25} | {'Answer':<10} | {'Verification Score':<18} | {'Correctness'}")
    print("-" * 70)
    methods = [
        ("Greedy Baseline", greedy_res.extracted_answer, greedy_res.composite_score),
        ("Best-of-N (PRM)", best_res.extracted_answer, best_res.composite_score),
        ("Majority Vote (Weighted)", weighted_vote["winner"], weighted_vote["best_trajectory"].composite_score if "best_trajectory" in weighted_vote else 0.0),
        ("Self-Correction", correction_result["final_trajectory"].extracted_answer, correction_result["final_trajectory"].composite_score)
    ]
    for name, ans, score in methods:
        ans_clean = aggregator.normalize_answer(ans)
        corr_str = "✅ PASS" if (ground_truth and ans_clean == aggregator.normalize_answer(ground_truth)) else "N/A"
        print(f"{name:<25} | {ans or 'N/A':<10} | {score:<18.3f} | {corr_str}")


def main():
    parser = argparse.ArgumentParser(description="Test-Time Compute (TTC) & Reasoning Search CLI")
    parser.add_argument("--problem_idx", type=int, default=0, help="Index of sample problem (0 or 1)")
    parser.add_argument("--n_samples", type=int, default=4, help="Number of rollouts for Best-of-N")
    parser.add_argument("--model_path", type=str, default=None, help="Optional model checkpoint path")
    args = parser.parse_args()

    run_test_time_compute_demo(
        problem_idx=args.problem_idx,
        n_samples=args.n_samples,
        model_path=args.model_path
    )


if __name__ == "__main__":
    main()
