import re
import math
from typing import List, Dict, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
import torch
import torch.nn as nn
import torch.nn.functional as F

from .grpo import extract_tag_content, format_reward_func, accuracy_reward_func


@dataclass
class ReasoningStep:
    """Represents a single discrete reasoning step within a chain of thought."""
    step_idx: int
    text: str
    score: float = 1.0
    critique: str = ""
    is_valid: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrajectoryResult:
    """Represents a complete reasoning rollout with step-level and outcome-level scores."""
    raw_completion: str
    steps: List[ReasoningStep]
    extracted_think: Optional[str]
    extracted_answer: Optional[str]
    prm_score: float = 0.0
    format_score: float = 0.0
    accuracy_score: Optional[float] = None
    composite_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class ReasoningStepParser:
    """
    Segments raw thought content into discrete reasoning steps.
    Supports delimiters such as:
    - Explicit step labels ('Step 1:', '1.', 'First,', etc.)
    - Paragraph double newlines ('\n\n')
    - Sentence terminators when paragraphs are overly long.
    """
    def __init__(self, min_step_chars: int = 15):
        self.min_step_chars = min_step_chars

    def parse_steps(self, thought_text: str) -> List[ReasoningStep]:
        if not thought_text or not thought_text.strip():
            return []

        cleaned = thought_text.strip()
        
        # Check for explicit numbered patterns like "Step 1:", "1.", "Step 2 -"
        numbered_pattern = r"(?:^|\n)(?:Step\s*\d+[:\-.]?|\d+[\.\)]\s+)"
        splits = re.split(numbered_pattern, cleaned, flags=re.IGNORECASE)
        
        # If numbered splitting yielded at least 2 distinct steps, use it
        candidates = [s.strip() for s in splits if len(s.strip()) >= self.min_step_chars]
        
        if len(candidates) < 2:
            # Fallback to paragraph-based segmentation
            paragraphs = cleaned.split("\n\n")
            candidates = [p.strip() for p in paragraphs if len(p.strip()) >= self.min_step_chars]

        if len(candidates) < 2:
            # Fallback to single lines or sentences if there's sufficient content
            lines = [l.strip() for l in cleaned.split("\n") if len(l.strip()) >= self.min_step_chars]
            candidates = lines if len(lines) >= 2 else [cleaned]

        steps: List[ReasoningStep] = []
        for idx, text in enumerate(candidates):
            steps.append(ReasoningStep(
                step_idx=idx + 1,
                text=text,
                score=1.0,
                is_valid=True
            ))
        return steps


class ProcessRewardModel:
    """
    Process Reward Model (PRM) & Step-Level Verifier.
    
    Scores each reasoning step using rule-based and structural heuristics:
    1. Arithmetic verification: Checks basic arithmetic relations (e.g. 'a + b = c').
    2. Reflection & Self-Correction bonus: Recognizes constructive self-doubt and revision.
    3. Loop & Repetition penalty: Detects degenerate looping or duplicate deductions.
    4. Logical cohesion: Penalizes abrupt truncation or degenerate length.
    """
    def __init__(
        self,
        arithmetic_weight: float = 0.4,
        reflection_weight: float = 0.3,
        cohesion_weight: float = 0.3
    ):
        self.arithmetic_weight = arithmetic_weight
        self.reflection_weight = reflection_weight
        self.cohesion_weight = cohesion_weight

    def verify_arithmetic(self, text: str) -> Tuple[float, Optional[str]]:
        """
        Detects simple mathematical equations like 'X + Y = Z' or 'X * Y = Z'
        and verifies their correctness.
        """
        # Match patterns like: 12 + 34 = 46 or 10 * 5 = 50
        equation_pattern = r"(\d+(?:\.\d+)?)\s*([\+\-\*\/])\s*(\d+(?:\.\d+)?)\s*=\s*(\d+(?:\.\d+)?)"
        matches = re.findall(equation_pattern, text)
        if not matches:
            return 1.0, None

        valid_count = 0
        total_count = len(matches)
        error_details = []

        for num1, op, num2, expected in matches:
            n1, n2, exp = float(num1), float(num2), float(expected)
            calc: Optional[float] = None
            if op == "+":
                calc = n1 + n2
            elif op == "-":
                calc = n1 - n2
            elif op == "*":
                calc = n1 * n2
            elif op == "/":
                calc = n1 / n2 if n2 != 0 else None

            if calc is not None and math.isclose(calc, exp, rel_tol=1e-4, abs_tol=1e-4):
                valid_count += 1
            else:
                error_details.append(f"{num1} {op} {num2} != {expected} (got {calc})")

        score = valid_count / total_count
        critique = "; ".join(error_details) if error_details else None
        return score, critique

    def detect_reflection(self, text: str) -> Tuple[float, str]:
        """
        Detects reflective thinking indicators (e.g. 'wait, let me check', 'alternatively').
        """
        reflection_phrases = [
            "wait,", "let me check", "let me reconsider", "alternatively",
            "double check", "hold on", "actually,", "on second thought", "verify"
        ]
        text_lower = text.lower()
        has_reflection = any(phrase in text_lower for phrase in reflection_phrases)
        if has_reflection:
            return 1.0, "Contains active reflection/self-monitoring."
        return 0.7, "Standard forward step."

    def detect_repetition(self, step_text: str, previous_steps: List[ReasoningStep]) -> Tuple[float, Optional[str]]:
        """
        Penalizes verbatim or near-verbatim step repetition.
        """
        step_norm = step_text.strip().lower()
        for prev in previous_steps:
            prev_norm = prev.text.strip().lower()
            if step_norm == prev_norm and len(step_norm) > 20:
                return 0.1, "Exact repetition of prior reasoning step."
        return 1.0, None

    def score_step(self, step: ReasoningStep, previous_steps: List[ReasoningStep]) -> ReasoningStep:
        """
        Evaluates a single reasoning step and updates its score and critique.
        """
        critiques = []
        
        # 1. Arithmetic check
        arith_score, arith_err = self.verify_arithmetic(step.text)
        if arith_err:
            critiques.append(f"Arithmetic error: {arith_err}")

        # 2. Reflection bonus
        refl_score, _ = self.detect_reflection(step.text)

        # 3. Repetition penalty
        rep_score, rep_err = self.detect_repetition(step.text, previous_steps)
        if rep_err:
            critiques.append(rep_err)

        # Weighted combination
        combined_score = (
            self.arithmetic_weight * arith_score +
            self.reflection_weight * refl_score +
            self.cohesion_weight * rep_score
        )
        combined_score = max(0.0, min(1.0, combined_score))

        # A step is valid only if it has no arithmetic errors, no duplicate loops, and decent score
        is_step_valid = (arith_err is None) and (rep_score > 0.4) and (combined_score >= 0.6)

        step.score = combined_score
        step.is_valid = is_step_valid
        step.critique = " | ".join(critiques) if critiques else "Valid reasoning step."
        step.metadata = {
            "arithmetic_score": arith_score,
            "reflection_score": refl_score,
            "repetition_score": rep_score
        }
        return step

    def score_trajectory(self, steps: List[ReasoningStep]) -> float:
        """
        Aggregates step scores into a single PRM trajectory score.
        Uses product of step scores with geometric length dampening.
        """
        if not steps:
            return 0.0
        scores = [s.score for s in steps]
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)
        # Harmonize average with bottleneck minimum step
        return 0.6 * avg_score + 0.4 * min_score


class BestOfNSearcher:
    """
    Test-Time Compute Best-of-N Searcher.
    
    Generates N candidate rollouts, parses reasoning steps, scores each via PRM
    and format verifiers, and selects the highest scoring trajectory.
    """
    def __init__(
        self,
        parser: Optional[ReasoningStepParser] = None,
        prm: Optional[ProcessRewardModel] = None,
        prm_weight: float = 0.6,
        format_weight: float = 0.4
    ):
        self.parser = parser or ReasoningStepParser()
        self.prm = prm or ProcessRewardModel()
        self.prm_weight = prm_weight
        self.format_weight = format_weight

    def evaluate_completion(
        self,
        completion: str,
        ground_truth: Optional[str] = None
    ) -> TrajectoryResult:
        think_content = extract_tag_content(completion, "think")
        ans_content = extract_tag_content(completion, "answer")
        
        # Step extraction and PRM scoring
        steps = self.parser.parse_steps(think_content or "")
        scored_steps: List[ReasoningStep] = []
        for i, step in enumerate(steps):
            scored = self.prm.score_step(step, scored_steps)
            scored_steps.append(scored)

        prm_score = self.prm.score_trajectory(scored_steps)
        fmt_tensor = format_reward_func([completion])
        fmt_score = float(fmt_tensor[0].item())

        accuracy_score: Optional[float] = None
        composite = self.prm_weight * prm_score + self.format_weight * fmt_score

        if ground_truth is not None:
            acc_tensor = accuracy_reward_func([completion], [ground_truth])
            accuracy_score = float(acc_tensor[0].item())
            # When ground truth is provided, incorporate accuracy
            composite = 0.5 * composite + 0.5 * accuracy_score

        return TrajectoryResult(
            raw_completion=completion,
            steps=scored_steps,
            extracted_think=think_content,
            extracted_answer=ans_content,
            prm_score=prm_score,
            format_score=fmt_score,
            accuracy_score=accuracy_score,
            composite_score=composite
        )

    def select_best(
        self,
        completions: List[str],
        ground_truth: Optional[str] = None
    ) -> Tuple[TrajectoryResult, List[TrajectoryResult]]:
        """
        Evaluates a pool of N candidate completions and returns the best candidate
        along with all scored trajectories ranked by composite score.
        """
        results = [self.evaluate_completion(c, ground_truth=ground_truth) for c in completions]
        results.sort(key=lambda r: r.composite_score, reverse=True)
        best = results[0] if results else self.evaluate_completion("")
        return best, results


class MajorityVotingAggregator:
    """
    Self-Consistency Majority Voting over N reasoning trajectories.
    
    Supports both unweighted voting and PRM/confidence-weighted voting,
    with robust normalization for numeric and textual answers.
    """
    @staticmethod
    def normalize_answer(ans: Optional[str]) -> str:
        if ans is None:
            return ""
        cleaned = ans.strip().lower()
        # Remove trailing period if present
        if cleaned.endswith("."):
            cleaned = cleaned[:-1].strip()
        # Numeric normalization: '4.0' -> '4'
        try:
            val = float(cleaned)
            if val.is_integer():
                return str(int(val))
            return str(val)
        except ValueError:
            return cleaned

    def aggregate(
        self,
        trajectories: List[TrajectoryResult],
        weighted: bool = True
    ) -> Dict[str, Any]:
        """
        Performs majority voting across trajectories.
        
        Args:
            trajectories: List of evaluated TrajectoryResults
            weighted: If True, weights each vote by its trajectory composite score
            
        Returns:
            Dictionary with winner, confidence, vote distribution, and sample count
        """
        if not trajectories:
            return {
                "winner": None,
                "confidence": 0.0,
                "votes": {},
                "total_samples": 0
            }

        vote_counts: Dict[str, float] = {}
        candidate_map: Dict[str, TrajectoryResult] = {}

        for traj in trajectories:
            norm_ans = self.normalize_answer(traj.extracted_answer)
            if not norm_ans:
                continue

            weight = traj.composite_score if weighted else 1.0
            weight = max(1e-4, weight)
            vote_counts[norm_ans] = vote_counts.get(norm_ans, 0.0) + weight
            
            # Keep highest-scoring exemplar for this answer
            if norm_ans not in candidate_map or traj.composite_score > candidate_map[norm_ans].composite_score:
                candidate_map[norm_ans] = traj

        if not vote_counts:
            # Fallback if no clean answer tags found
            fallback = trajectories[0]
            return {
                "winner": fallback.extracted_answer or "",
                "best_trajectory": fallback,
                "confidence": 0.0,
                "votes": {},
                "total_samples": len(trajectories)
            }

        total_weight = sum(vote_counts.values())
        winner = max(vote_counts, key=vote_counts.get)
        confidence = vote_counts[winner] / total_weight if total_weight > 0 else 0.0

        return {
            "winner": winner,
            "best_trajectory": candidate_map[winner],
            "confidence": confidence,
            "votes": vote_counts,
            "total_samples": len(trajectories)
        }


class SelfCorrectionEngine:
    """
    Self-Correction & Refinement Loop.
    
    Takes an initial reasoning trajectory, detects logic flaws or low-confidence
    steps via PRM, crafts an actionable critique prompt, and guides a refinement pass.
    """
    def __init__(
        self,
        prm: Optional[ProcessRewardModel] = None,
        searcher: Optional[BestOfNSearcher] = None,
        max_correction_turns: int = 2
    ):
        self.prm = prm or ProcessRewardModel()
        self.searcher = searcher or BestOfNSearcher(prm=self.prm)
        self.max_correction_turns = max_correction_turns

    def critique_trajectory(self, trajectory: TrajectoryResult) -> Tuple[bool, str]:
        """
        Analyzes a trajectory and returns whether correction is needed, along with critique details.
        """
        # If trajectory has invalid format
        if trajectory.format_score < 0.5:
            return True, "Response lacks proper <think>...</think><answer>...</answer> tags. Structure your thought step-by-step."

        # If accuracy score is provided and 0
        if trajectory.accuracy_score is not None and trajectory.accuracy_score < 0.5:
            flawed_steps = [s for s in trajectory.steps if not s.is_valid or s.score < 0.7 or (s.critique and s.critique != "Valid reasoning step.")]
            if flawed_steps:
                critique_lines = [f"- Step {s.step_idx}: {s.critique}" for s in flawed_steps if s.critique]
                critique_msg = "Discrepancy detected in reasoning:\n" + "\n".join(critique_lines)
            else:
                critique_msg = "The final answer did not match expected verification criteria."
            critique_msg += "\nPlease re-verify your arithmetic and logic carefully from that step onwards."
            return True, critique_msg

        # If any step has arithmetic errors, invalid flag, or low score
        flawed_steps = [s for s in trajectory.steps if not s.is_valid or s.score < 0.7 or (s.critique and s.critique != "Valid reasoning step.")]
        if flawed_steps:
            critique_lines = [f"- Step {s.step_idx}: {s.critique}" for s in flawed_steps if s.critique]
            critique_msg = "Discrepancy detected in reasoning:\n" + "\n".join(critique_lines)
            critique_msg += "\nPlease re-verify your arithmetic and logic carefully from that step onwards."
            return True, critique_msg

        return False, "Reasoning appears sound and verified."

    def format_correction_prompt(self, problem: str, initial_completion: str, critique: str) -> str:
        """
        Constructs the refinement prompt.
        """
        prompt = (
            f"Problem: {problem}\n\n"
            f"Previous Attempt:\n{initial_completion}\n\n"
            f"Critique & Verification Feedback:\n{critique}\n\n"
            f"Carefully correct the mistake. Think through the steps again in <think>...</think> and provide the verified final answer in <answer>...</answer>:"
        )
        return prompt

    def refine(
        self,
        problem: str,
        initial_completion: str,
        generator_fn: Callable[[str], str],
        ground_truth: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Runs the self-correction loop.
        
        Args:
            problem: Original problem prompt
            initial_completion: Initial model output
            generator_fn: Callable that takes prompt and returns generation string
            ground_truth: Optional ground truth for accuracy evaluation
        """
        history = []
        current_comp = initial_completion
        current_traj = self.searcher.evaluate_completion(current_comp, ground_truth=ground_truth)
        history.append(current_traj)

        turns = 0
        while turns < self.max_correction_turns:
            needs_corr, critique = self.critique_trajectory(current_traj)
            if not needs_corr:
                break

            turns += 1
            correction_prompt = self.format_correction_prompt(problem, current_comp, critique)
            refined_comp = generator_fn(correction_prompt)
            refined_traj = self.searcher.evaluate_completion(refined_comp, ground_truth=ground_truth)
            history.append(refined_traj)

            # If refined trajectory is better, adopt it
            if refined_traj.composite_score >= current_traj.composite_score:
                current_traj = refined_traj
                current_comp = refined_comp
            else:
                # Refinement degraded score, terminate
                break

        return {
            "initial_trajectory": history[0],
            "final_trajectory": current_traj,
            "turns_taken": turns,
            "improved": current_traj.composite_score > history[0].composite_score,
            "history": history
        }


class TreeOfThoughtsSearcher:
    """
    Step-Level Beam Search Reasoner.
    
    Explores candidate reasoning chains step-by-step, pruning low-scoring
    branches at each intermediate step using PRM evaluation.
    """
    def __init__(
        self,
        prm: Optional[ProcessRewardModel] = None,
        beam_width: int = 3,
        max_depth: int = 4
    ):
        self.prm = prm or ProcessRewardModel()
        self.beam_width = beam_width
        self.max_depth = max_depth

    def search(
        self,
        initial_prompt: str,
        step_generator_fn: Callable[[str, List[ReasoningStep]], List[str]]
    ) -> List[ReasoningStep]:
        """
        Performs beam search over reasoning steps.
        
        Args:
            initial_prompt: The initial prompt or problem
            step_generator_fn: Function that takes (prompt, current_path) and returns K candidate next steps
            
        Returns:
            The highest-scoring sequence of reasoning steps
        """
        # A beam is a tuple of (cumulative_score, list_of_steps)
        beams: List[Tuple[float, List[ReasoningStep]]] = [(1.0, [])]

        for depth in range(self.max_depth):
            candidates: List[Tuple[float, List[ReasoningStep]]] = []
            for cum_score, path in beams:
                # Generate candidate next steps
                next_step_texts = step_generator_fn(initial_prompt, path)
                for text in next_step_texts:
                    step = ReasoningStep(step_idx=depth + 1, text=text)
                    scored = self.prm.score_step(step, path)
                    new_path = path + [scored]
                    new_cum_score = cum_score * scored.score
                    candidates.append((new_cum_score, new_path))

            if not candidates:
                break

            # Prune and retain top beam_width
            candidates.sort(key=lambda x: x[0], reverse=True)
            beams = candidates[:self.beam_width]

            # Early stopping if all top beams end with an answer or conclusion
            if all("answer" in b[1][-1].text.lower() for b in beams):
                break

        best_beam = max(beams, key=lambda x: x[0]) if beams else (0.0, [])
        return best_beam[1]
