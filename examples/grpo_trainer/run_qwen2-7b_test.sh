set -x

project_name="verl_grpo_example_code-qwen2.5-0.5B-io-reward"
experiment_name="qwen2.5-0.5B-io-reward"

model_path=/share/collab/codemodel/models/Qwen/Qwen2.5-Coder-1.5B-Instruct

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=/nfs_global/S/pengxiong/dataset/code-r1-12k/data/train-00000-of-00001.parquet \
    data.val_files=/nfs_global/S/pengxiong/dataset/code-r1-12k/data/test-00000-of-00001.parquet \
    data.train_batch_size=1024 \
    data.max_prompt_length=512 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=/share/collab/codemodel/models/Qwen/Qwen2.5-0.5B-Instruct  \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=40 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.enable=False\
    custom_reward_function.path=/workspace/S/pengxiong/verl_proj_new/verl-0.4.0/verl/utils/reward_score/code_io_reward.py \
    custom_reward_function.name=io_execution_reward \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=0 \
    trainer.total_epochs=15 \
    trainer.default_local_dir=/nfs_global/S/pengxiong/checkpoint/verl-new-proj/checkpoints/$project_name/$experiment_name \
    trainer.resume_mode=resume_path \
    trainer.resume_from_path=/nfs_global/S/pengxiong/checkpoint/verl-new-proj/checkpoints/verl_grpo_example_code-qwen2.5-1.5B-io-reward/qwen2.5-1.5B-with-val/global_step_60 \
    2>&1 | tee $project_name-$experiment_name.log
