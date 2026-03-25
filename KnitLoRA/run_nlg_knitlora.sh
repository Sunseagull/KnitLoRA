export num_gpus=1
export CUBLAS_WORKSPACE_CONFIG=":16:8" # https://docs.nvidia.com/cuda/cublas/index.html#cublasApi_reproducibility
export PYTHONHASHSEED=0
export NCCL_DEBUG=WARN
export TOKENIZERS_PARALLELISM=false
begin_exp=101
task_name='gsm8k'
knit_merge_types=("none" "dp_merge" "di_merge")


for i in {0..2}
do
  echo '==============================begin new exp====================================='
  echo $i
  exp="$((begin_exp+i))"
  export output_dir='~/autodl-tmp/reslora/examples/NLG/save/exp_'$exp'/'$task_name
  torchrun --nproc_per_node=$num_gpus \
  examples/reason/run_nlg.py \
  --deepspeed ../ds_config.json \
  --model_name_or_path "/root/autodl-tmp/work/models/Llama-3.2-1B" \
  --task_name $task_name \
  --res_flag 1 \
  --pre_num -1 \
  --knit_merge_type ${knit_merge_types[$i]} \
  --do_train \
  --do_eval \
  --predict_with_generate \
  --max_source_length 500 \
  --max_target_length 500 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --per_device_eval_batch_size 8 \
  --learning_rate 1e-4 \
  --num_train_epochs 0 \
  --output_dir $output_dir/model \
  --result_path $output_dir/result \
  --overwrite_output_dir \
  --logging_steps 10 \
  --logging_dir $output_dir/log \
  --evaluation_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 1 \
  --warmup_ratio 0.06 \
  --lora_r 4 \
  --lora_alpha 8 \
  --seed 0 \
  --weight_decay 0.1 \
  --method "reslora" \
  --knit_structure 1 \
  --debug_flag 0
done

