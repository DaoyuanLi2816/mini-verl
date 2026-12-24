"""Unit and toy integration tests for verl v0.10.0 v6, DAPO, GSPO, CISPO, topk_tail."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from miniverl.algorithms.contract import ADVANTAGE_IMPLEMENTATION_VERSION
from miniverl.bridge import direct_v6
from miniverl.config.models import RunConfig
from tests.conftest import requires_torch


@requires_torch
def test_gspo_matches_exact_sequence_geometric_mean_gradient() -> None:
    import torch

    from miniverl.algorithms.policy import gspo_policy_loss

    torch.manual_seed(7)
    cur = torch.randn(3, 6, requires_grad=True)
    old = cur.detach() + 0.15 * torch.randn(3, 6)
    adv = torch.tensor([[1.2], [-0.8], [0.5]]).expand(3, 6)
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ]
    )

    out = gspo_policy_loss(
        current_log_probs=cur,
        old_log_probs=old,
        advantages=adv,
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
    )
    # Sequence-averaged per-sequence loss: mean over rows of sequence mean
    seq_lens = mask.sum(dim=-1)
    gspo_seq_loss = ((out.per_token_loss * mask).sum(dim=-1) / seq_lens).mean()
    gspo_seq_loss.backward()
    grad_gspo = cur.grad.detach().clone()

    # Direct exact sequence-level formula without straight-through trick
    cur2 = cur.detach().clone().requires_grad_(True)
    seq_log_r = ((cur2 - old) * mask).sum(dim=-1) / seq_lens
    s = torch.exp(seq_log_r.clamp(-20.0, 20.0))
    seq_adv = adv[:, 0]
    l1 = -seq_adv * s
    l2 = -seq_adv * s.clamp(0.8, 1.28)
    clipped = torch.maximum(l1, l2)
    dual = torch.minimum(-seq_adv * 3.0, clipped)
    exact_loss = torch.where(seq_adv < 0, dual, clipped).mean()
    exact_loss.backward()

    assert torch.allclose(gspo_seq_loss.detach(), exact_loss.detach(), atol=1e-5)
    assert torch.allclose(grad_gspo, cur2.grad.detach(), atol=1e-5)


@requires_torch
@pytest.mark.parametrize("chunk_size", [1, 2, 5, 32])
def test_gspo_chunked_projection_matches_unchunked_across_trajectories(chunk_size: int) -> None:
    import torch

    from miniverl.losses.chunked import VerlRLTargetProvider, chunked_selected_position_loss
    from miniverl.training.batching import concatenate_target_providers

    torch.manual_seed(11)
    h1 = torch.randn(7, 16, requires_grad=True)
    h2 = torch.randn(5, 16, requires_grad=True)
    head = torch.nn.Linear(16, 32, bias=False)
    t1 = torch.randint(0, 32, (7,))
    t2 = torch.randint(0, 32, (5,))
    old1 = torch.randn(7) * 0.2 - 3.0
    old2 = torch.randn(5) * 0.2 - 3.0
    adv1 = torch.full((7,), 0.9)
    adv2 = torch.full((5,), -0.6)

    def _run(cs: int) -> tuple[float, torch.Tensor]:
        hidden = torch.cat([h1.detach(), h2.detach()], dim=0).requires_grad_(True)
        p1 = VerlRLTargetProvider(
            target_token_ids=t1,
            old_actor_log_probs=old1,
            advantages=adv1,
            policy_loss_mode="gspo",
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
        )
        p2 = VerlRLTargetProvider(
            target_token_ids=t2,
            old_actor_log_probs=old2,
            advantages=adv2,
            policy_loss_mode="gspo",
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
        )
        cat = concatenate_target_providers([p1, p2], [7, 5])
        weights = torch.ones(12)
        out = chunked_selected_position_loss(
            hidden_states=hidden,
            lm_head=head,
            weights=weights,
            provider=cat,
            chunk_size=cs,
            backward=True,
        )
        assert out.grad_hidden is not None
        return out.loss, out.grad_hidden.detach().clone()

    ref_loss, ref_grad = _run(64)
    got_loss, got_grad = _run(chunk_size)
    assert abs(got_loss - ref_loss) < 1e-5
    assert torch.allclose(got_grad, ref_grad, atol=1e-5, rtol=1e-5)


@requires_torch
def test_cispo_keeps_clamped_gradient_on_clipped_tokens() -> None:
    import torch

    from miniverl.algorithms.policy import (
        cispo_policy_loss,
        clipped_policy_loss,
        compute_policy_loss,
    )

    cur = torch.tensor([-1.0, -0.5, -2.0], requires_grad=True)
    # ratios: exp(0.8)=2.225 (clipped high > 1.28), exp(0)=1.0, exp(-0.8)=0.449 (clipped low < 0.8)
    old = torch.tensor([-1.8, -0.5, -1.2])
    adv = torch.tensor([1.0, 1.0, 1.0])
    mask = torch.ones(3)

    out = cispo_policy_loss(
        current_log_probs=cur,
        old_log_probs=old,
        advantages=adv,
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
    )
    out.loss.backward()
    # Gradient w.r.t. cur_t is -(clipped_weight_t * adv_t) / 3
    expected_grad = -torch.tensor([1.28, 1.0, 0.8]) / 3.0
    assert torch.allclose(cur.grad, expected_grad, atol=1e-5)
    assert out.metrics["pg_clipfrac"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert out.metrics["pg_clipfrac_lower"] == pytest.approx(1.0 / 3.0, abs=1e-4)

    # Dispatch check
    via_dispatch = compute_policy_loss(
        mode="cispo",
        current_log_probs=cur.detach(),
        old_log_probs=old,
        advantages=adv,
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
    )
    assert torch.allclose(via_dispatch.per_token_loss, out.per_token_loss.detach())
    # Vanilla comparison confirms CISPO differs from PPO when clipped
    vanilla = clipped_policy_loss(
        current_log_probs=cur.detach(),
        old_log_probs=old,
        advantages=adv,
        response_mask=mask,
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
    )
    assert not torch.allclose(vanilla.per_token_loss, out.per_token_loss.detach())


@requires_torch
def test_dapo_overlong_reward_penalty_shape_and_bounds() -> None:
    import torch

    from miniverl.algorithms.advantages import dapo_overlong_reward_penalty

    penalties = dapo_overlong_reward_penalty(
        [100, 128, 160, 256, 300],
        max_response_length=256,
        buffer_len=128,
        penalty_factor=1.0,
    )
    expected = torch.tensor([0.0, 0.0, -32.0 / 128.0, -1.0, -1.0])
    assert torch.allclose(penalties, expected, atol=1e-6)
    assert torch.allclose(
        dapo_overlong_reward_penalty([200], max_response_length=256, buffer_len=0),
        torch.tensor([0.0]),
    )


@requires_torch
def test_verl_forward_kl_topk_tail_is_nonnegative_and_exact_at_full_vocab() -> None:
    import torch

    from miniverl.losses.exact import exact_divergence
    from miniverl.losses.verl_topk import verl_forward_kl_topk_tail

    torch.manual_seed(19)
    teacher_logits = torch.randn(4, 12)
    student_logits = torch.randn(4, 12, requires_grad=True)
    teacher_lp = torch.log_softmax(teacher_logits, dim=-1)

    # Full vocab k == V -> matches exact forward KL
    top_vals, top_ids = torch.topk(teacher_lp, k=12, dim=-1)
    out_full = verl_forward_kl_topk_tail(student_logits, top_vals, top_ids)
    exact = exact_divergence(teacher_logits, student_logits, divergence="forward_kl")
    assert torch.allclose(out_full.loss, exact, atol=1e-5)

    # Partial top-k: non-negative and zero when student == teacher
    k_vals, k_ids = torch.topk(teacher_lp, k=4, dim=-1)
    out_same = verl_forward_kl_topk_tail(teacher_logits, k_vals, k_ids)
    assert torch.allclose(out_same.loss, torch.zeros(4), atol=1e-5)

    out_partial = verl_forward_kl_topk_tail(student_logits, k_vals, k_ids)
    assert bool((out_partial.loss >= 0.0).all())
    out_partial.loss.sum().backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_direct_v6_compiles_dapo_gspo_cispo_overlong_vllm_and_custom_reward(
    tmp_path: Path,
) -> None:
    base_yaml = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "miniverl"
        / "resources"
        / "verl_direct_grpo.yaml"
    )
    source = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    source["algorithm"]["adv_estimator"] = "dapo"
    source["actor_rollout_ref"]["actor"]["policy_loss"] = {"loss_mode": "gspo"}
    source["actor_rollout_ref"]["actor"]["clip_ratio_low"] = 0.2
    source["actor_rollout_ref"]["actor"]["clip_ratio_high"] = 0.28
    source["actor_rollout_ref"]["rollout"]["quantization"] = {"enable": False, "method": None}
    source["actor_rollout_ref"]["rollout"]["calculate_log_probs"] = True
    source["reward_model"] = {"overlong_buffer": {"enable": True, "len": 64, "penalty_factor": 1.0}}
    reward_script = tmp_path / "my_reward.py"
    reward_script.write_text(
        "def compute_score(data_source, solution_str, ground_truth, extra_info=None):\n"
        "    return 1.0\n",
        encoding="utf-8",
    )
    source["custom_reward_function"] = {"path": str(reward_script), "name": "compute_score"}
    cfg_path = tmp_path / "verl_v010_dapo_gspo.yaml"
    cfg_path.write_text(yaml.safe_dump(source, sort_keys=False), encoding="utf-8")

    report = direct_v6.compile_direct(
        cfg_path,
        bindings=["rollout.backend=vllm", "vllm.sleep_mode=true"],
    )
    assert report["profile"] == direct_v6.PROFILE
    assert report["upstream_tag"] == "v0.10.0"
    assert report["semantic_status"] == "accepted", report["rejections"]
    assert report["v6_semantics"]["policy_loss_mode"] == "gspo"
    assert report["v6_semantics"]["algorithm_override"] == "dapo"
    assert report["v6_semantics"]["overlong_buffer_len"] == 64
    assert report["v6_semantics"]["rollout_backend"] == "vllm"
    assert report["v6_semantics"]["vllm_sleep_mode"] is True

    # Auto-bound custom_reward_function appears in runtime_bindings
    rf_binding = next(
        row for row in report["runtime_bindings"] if row["binding"] == "reward.function"
    )
    assert rf_binding["bound"] == f"{reward_script}:compute_score"
    assert rf_binding.get("derived") == "from custom_reward_function"

    # Build native RunConfig and verify every v6 setting propagated
    native = direct_v6.build_native(report["effective_source"], cycles=2)
    assert native["algorithm"]["name"] == "dapo"
    assert native["algorithm"]["overlong_buffer_len"] == 64
    assert native["loss"]["policy_loss_mode"] == "gspo"
    assert native["loss"]["clip_ratio_high"] == 0.28
    assert native["rollout"]["backend"] == "vllm"
    assert native["rollout"]["engine"]["logprob_source"] == "hf_recompute"
    assert native["rollout"]["engine"]["sleep_mode"] is True
    assert native["run"]["profile_identity"]["profile_name"] == direct_v6.PROFILE

    # Unsupported active quantization fails closed
    bad = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    bad["actor_rollout_ref"]["rollout"]["quantization"] = {"enable": True, "method": "fp8"}
    bad_path = tmp_path / "bad_quant.yaml"
    bad_path.write_text(yaml.safe_dump(bad, sort_keys=False), encoding="utf-8")
    bad_report = direct_v6.compile_direct(bad_path)
    assert bad_report["semantic_status"] == "rejected"


@requires_torch
@pytest.mark.parametrize(
    ("algorithm_name", "policy_loss_mode"),
    [("dapo", "vanilla"), ("grpo", "gspo"), ("grpo", "cispo")],
)
def test_toy_rl_trainer_runs_dapo_gspo_cispo_end_to_end(
    tmp_path: Path, algorithm_name: str, policy_loss_mode: str
) -> None:
    from miniverl.trainer import OPDTrainer

    cfg = RunConfig.model_validate(
        {
            "run": {
                "name": f"toy-{algorithm_name}-{policy_loss_mode}",
                "mode": "rl",
                "seed": 17,
                "output_dir": str(tmp_path),
            },
            "models": {
                "backend": "toy",
                "device": "cpu",
                "student": {"model_id": "toy-student"},
            },
            "source": {"kind": "environment"},
            "environment": {
                "name": "calculator",
                "train_tasks": 4,
                "eval_tasks": 2,
                "test_tasks": 0,
                "difficulty": "easy",
            },
            "rollout": {
                "max_turns": 1,
                "max_new_tokens_per_turn": 16,
                "max_total_tokens": 768,
                "temperature": 0.9,
                "record_logprobs": True,
                "samples_per_prompt": 2,
            },
            "selection": {"selector": "all_model_tokens"},
            "loss": {
                "mode": "verl_rl_policy",
                "aggregation": "token-mean",
                "policy_loss_mode": policy_loss_mode,
                "clip_ratio_low": 0.2,
                "clip_ratio_high": 0.28,
                "chunk_size": 4,
            },
            "reward": {"enabled": True, "provider": "environment_verifier"},
            "algorithm": {
                "name": algorithm_name,
                "implementation_version": ADVANTAGE_IMPLEMENTATION_VERSION,
                "overlong_buffer_len": 4 if algorithm_name == "dapo" else 0,
                "overlong_penalty_factor": 0.5,
            },
            "train": {
                "cycles": 1,
                "rollouts_per_cycle": 2,
                "gradient_accumulation_steps": 4,
                "learning_rate": 1e-3,
            },
            "eval": {"enabled": False, "baseline_enabled": False},
            "report": {"enabled": False},
        }
    )
    with OPDTrainer.from_config(cfg) as trainer:
        result = trainer.train()
    assert result.global_step == 1
    assert (result.run_dir / "metrics.jsonl").is_file()
